"""Incremental reader/writer for the capture_inline activation disk log.

On-disk format is byte-identical to xllamacpp.py:ActivsSaver:

    int32 ndim, int32 shape[ndim], int32 len(name), name bytes,
    int64 len(gzip), gzip(f32 data)

Every llama_decode() ubatch appends a triple:
    inp_tokens (1,n), l_out-<K> (n,n_embd), result_norm (n,n_embd)
"""
from __future__ import annotations

import gzip
import os
import struct
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

IM_END = 261


class CaptureAlignmentError(RuntimeError):
    pass


class CaptureBatch:
    """Result of reading newly appended capture triples.

    Iterable as (tokens, lmid, llast, new_off) for compatibility with the plan.
    """
    __slots__ = ("tokens", "lmid", "llast", "new_off", "triples")

    def __init__(self, tokens, lmid, llast, new_off, triples=None):
        self.tokens = tokens
        self.lmid = lmid
        self.llast = llast
        self.new_off = int(new_off)
        self.triples = list(triples or [])

    def __iter__(self):
        yield self.tokens
        yield self.lmid
        yield self.llast
        yield self.new_off

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return tuple(self)[i]

    @property
    def n_rows(self):
        return int(len(self.tokens))

    @property
    def n_triples(self):
        return len(self.triples)

    def __repr__(self):
        return ("CaptureBatch(n_rows=%d, n_triples=%d, new_off=%d)" %
                (self.n_rows, self.n_triples, self.new_off))


def mark(path: str) -> int:
    return os.path.getsize(path) if os.path.exists(path) else 0


def _write_chunk_fp(f, name: str, arr: np.ndarray, compresslevel: int = 0):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    shape = np.asarray(a.shape, dtype=np.int32)
    name_b = name.encode("ascii", errors="replace")
    comp = gzip.compress(a.tobytes(), compresslevel=compresslevel, mtime=0)
    f.write(struct.pack("<i", len(shape)))
    f.write(shape.astype("<i4").tobytes())
    f.write(struct.pack("<i", len(name_b)))
    f.write(name_b)
    f.write(struct.pack("<q", len(comp)))
    f.write(comp)


def write_chunk(path: str, name: str, arr: np.ndarray,
                compresslevel: int = 0) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "ab") as f:
        _write_chunk_fp(f, name, arr, compresslevel)
        f.flush()
        return f.tell()


def append_triple_file(path: str, tokens, lmid: np.ndarray, llast: np.ndarray,
                       lname: str = "l_out-19", compresslevel: int = 0) -> int:
    toks = np.asarray(tokens, dtype=np.float32).reshape(1, -1)
    lm = np.asarray(lmid, dtype=np.float32)
    ll = np.asarray(llast, dtype=np.float32)
    if lm.ndim == 1:
        lm = lm[None]
    if ll.ndim == 1:
        ll = ll[None]
    if lm.shape[0] != toks.shape[1] or ll.shape[0] != toks.shape[1]:
        raise ValueError("row/token mismatch: %d tokens, lmid=%s llast=%s" %
                         (toks.shape[1], lm.shape, ll.shape))
    with open(path, "ab") as f:
        _write_chunk_fp(f, "inp_tokens", toks, compresslevel)
        _write_chunk_fp(f, lname, lm, compresslevel)
        _write_chunk_fp(f, "result_norm", ll, compresslevel)
        f.flush()
        return f.tell()


def _iter_complete_chunks(path: str, offset: int = 0):
    """Yield (name, array, end_offset) for complete chunks after offset.

    Stops silently at the first incomplete chunk (possibly still being written).
    """
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        f.seek(int(offset))
        while True:
            pos = f.tell()
            head = f.read(4)
            if len(head) < 4:
                return
            ndim = struct.unpack("<i", head)[0]
            if ndim < 1 or ndim > 4:
                raise CaptureAlignmentError("bad ndim %d at offset %d" %
                                            (ndim, pos))
            raw = f.read(4 * ndim)
            if len(raw) < 4 * ndim:
                return
            shape = list(struct.unpack("<%di" % ndim, raw))
            raw = f.read(4)
            if len(raw) < 4:
                return
            nl = struct.unpack("<i", raw)[0]
            name_b = f.read(nl)
            if len(name_b) < nl:
                return
            raw = f.read(8)
            if len(raw) < 8:
                return
            nb = struct.unpack("<q", raw)[0]
            comp = f.read(nb)
            if len(comp) < nb:
                return
            try:
                data = np.frombuffer(gzip.decompress(comp), dtype="<f4")
            except Exception as e:
                raise CaptureAlignmentError(
                    "bad gzip chunk %r at offset %d: %s" %
                    (name_b, pos, e))
            data = data.reshape(shape).copy()
            yield name_b.decode("ascii", errors="replace"), data, f.tell()


def read_chunks(path: str, offset: int = 0):
    for name, arr, _ in _iter_complete_chunks(path, offset):
        yield name, arr


def _triples_from_chunks(chunks):
    """Group ordered (name, array, end_off) chunks into complete triples."""
    out = []
    cur: Dict[str, np.ndarray] = {}
    cur_end = None
    for name, arr, end_off in chunks:
        if name in cur:
            # a new triple started before the previous one completed
            cur = {}
        cur[name] = arr
        cur_end = end_off
        if "inp_tokens" in cur and "result_norm" in cur and \
           any(k.startswith("l_out-") for k in cur):
            lname = next(k for k in cur if k.startswith("l_out-"))
            out.append({
                "tokens": cur["inp_tokens"].reshape(-1).astype(np.int64),
                "lout": cur[lname].astype(np.float32),
                "norm": cur["result_norm"].astype(np.float32),
                "lname": lname,
                "end_off": cur_end,
            })
            cur = {}
    return out


def read_triples(path: str, offset: int = 0) -> List[Dict[str, Any]]:
    return _triples_from_chunks(_iter_complete_chunks(path, offset))


def read_triples_since(path: str, offset: int = 0,
                       timeout: float = 2.0, poll: float = 0.05,
                       min_rows: int = 0,
                       raise_on_timeout: bool = False
                       ) -> Tuple[List[Dict[str, Any]], int]:
    """Poll path until at least min_rows complete rows appear after offset.

    Only complete triples are consumed; the returned new offset points just
    after the last complete triple so an in-flight trailing triple is left
    untouched for the next call.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        triples = read_triples(path, offset)
        nrows = sum(len(t["tokens"]) for t in triples)
        if nrows >= min_rows and (triples or min_rows == 0):
            new_off = triples[-1]["end_off"] if triples else offset
            return triples, int(new_off)
        if time.monotonic() >= deadline:
            if raise_on_timeout:
                raise TimeoutError(
                    "capture timeout after %.2fs at offset %d: %d/%d rows" %
                    (timeout, offset, nrows, min_rows))
            new_off = triples[-1]["end_off"] if triples else offset
            return triples, int(new_off)
        time.sleep(poll)


def read_since(path: str, offset: int = 0, timeout: float = 2.0,
               poll: float = 0.05, min_rows: int = 1,
               raise_on_timeout: bool = False) -> CaptureBatch:
    triples, new_off = read_triples_since(
        path, offset, timeout=timeout, poll=poll, min_rows=min_rows,
        raise_on_timeout=raise_on_timeout)
    if not triples:
        return CaptureBatch(np.zeros((0,), dtype=np.int64),
                            np.zeros((0, 0), dtype=np.float32),
                            np.zeros((0, 0), dtype=np.float32),
                            new_off, triples=[])
    tokens = np.concatenate([t["tokens"] for t in triples]).astype(np.int64)
    lmid = np.concatenate([t["lout"] for t in triples], axis=0).astype(np.float32)
    llast = np.concatenate([t["norm"] for t in triples], axis=0).astype(np.float32)
    return CaptureBatch(tokens, lmid, llast, new_off, triples=triples)


class CaptureLog:
    """Stateful incremental reader with a persistent byte offset."""
    def __init__(self, path: str, offset: int = 0, poll: float = 0.05,
                 timeout: float = 2.0):
        self.path = path
        self.off = int(offset)
        self.poll = poll
        self.timeout = timeout

    def mark(self) -> int:
        return mark(self.path)

    def reset(self):
        self.off = 0
        return self

    def seek(self, offset: int):
        self.off = int(offset)
        return self

    def read_chunks(self, offset: Optional[int] = None):
        off = self.off if offset is None else int(offset)
        return read_chunks(self.path, off)

    def read_triples(self, offset: Optional[int] = None):
        off = self.off if offset is None else int(offset)
        return read_triples(self.path, off)

    def read_since(self, offset: Optional[int] = None,
                   timeout: Optional[float] = None,
                   min_rows: int = 1,
                   raise_on_timeout: bool = False) -> CaptureBatch:
        off = self.off if offset is None else int(offset)
        to = self.timeout if timeout is None else timeout
        batch = read_since(self.path, off, timeout=to, poll=self.poll,
                           min_rows=min_rows,
                           raise_on_timeout=raise_on_timeout)
        self.off = batch.new_off
        return batch


def filter_dummy_triples(triples):
    return [t for t in triples
            if not (len(t["tokens"]) <= 2 and
                    int(np.abs(t["tokens"]).sum()) == 0)]


def triples_to_sequence(triples, drop_dummy: bool = True):
    if drop_dummy:
        triples = filter_dummy_triples(triples)
    if not triples:
        return (np.zeros((0,), dtype=np.int64),
                np.zeros((0, 0), dtype=np.float32),
                np.zeros((0, 0), dtype=np.float32))
    tokens = np.concatenate([t["tokens"] for t in triples]).astype(np.int64)
    lmid = np.concatenate([t["lout"] for t in triples], axis=0).astype(np.float32)
    llast = np.concatenate([t["norm"] for t in triples], axis=0).astype(np.float32)
    return tokens, lmid, llast


def _find_prefill(triples, n_prompt):
    for i in range(len(triples)):
        s = 0
        for j in range(i, len(triples)):
            s += len(triples[j]["tokens"])
            if s == n_prompt:
                return i, j
            if s > n_prompt:
                break
    return None, None


def read_rollout(path: str, offset: int, n_prompt: int, gen_tokens,
                 im_end: int = IM_END) -> Dict[str, Any]:
    triples = read_triples(path, offset)
    if not triples:
        raise CaptureAlignmentError("no chunks appended since offset %d" % offset)
    i, j = _find_prefill(triples, n_prompt)
    if i is None:
        raise CaptureAlignmentError(
            "no run of ubatches sums to n_prompt=%d (have %s)" %
            (n_prompt, [len(t["tokens"]) for t in triples]))
    pre = triples[i:j + 1]
    dec = triples[j + 1:]
    prompt_ids = np.concatenate([t["tokens"] for t in pre]).astype(np.int64)
    decoded = [int(t["tokens"][0]) for t in dec]
    lrows = np.concatenate([t["lout"] if "lout" in t else t["lout"]
                            for t in pre + dec], axis=0)[n_prompt - 1:]
    nrows = np.concatenate([t["norm"] for t in pre + dec], axis=0)[n_prompt - 1:]
    gen = [int(t) for t in gen_tokens]
    if len(lrows) != len(gen):
        raise CaptureAlignmentError(
            "row/token mismatch: %d rows, %d returned tokens (prompt split %s)"
            % (len(lrows), len(gen), [len(t["tokens"]) for t in pre]))
    if decoded != gen[:-1]:
        raise CaptureAlignmentError("decoded ubatch ids != returned tokens[:-1]")
    return {
        "prompt_ids": [int(t) for t in prompt_ids],
        "gen_tokens": gen,
        "targets": gen,
        "lrows": lrows.astype(np.float16),
        "nrows": nrows.astype(np.float16),
        "n_gen": len(gen) - 1,
        "n_prefill_ub": len(pre),
    }


def read_rollout_full(path: str, offset: int = 0,
                      im_end: int = IM_END) -> Dict[str, Any]:
    triples = read_triples(path, offset)
    if not triples:
        raise CaptureAlignmentError("no chunks appended since offset %d" % offset)
    triples = filter_dummy_triples(triples)
    if not triples:
        raise CaptureAlignmentError(
            "only the graph-reservation probe since offset %d" % offset)
    last = 0
    for i, t in enumerate(triples):
        if len(t["tokens"]) > 1:
            last = i
    pre, dec = triples[:last + 1], triples[last + 1:]
    prompt_ids = np.concatenate([t["tokens"] for t in pre]).astype(np.int64)
    fed = np.array([int(t["tokens"][0]) for t in dec], dtype=np.int64)
    ids = np.concatenate([prompt_ids, fed])
    targets = np.concatenate([ids[1:], np.array([im_end], dtype=np.int64)])
    lrows = np.concatenate([t["lout"] for t in pre + dec], axis=0)
    nrows = np.concatenate([t["norm"] for t in pre + dec], axis=0)
    npt, ngen = len(prompt_ids), len(fed)
    if len(lrows) != len(targets):
        raise CaptureAlignmentError(
            "row/target mismatch: %d rows, %d targets (prefill ubatches %s)"
            % (len(lrows), len(targets), [len(t["tokens"]) for t in pre]))
    gen_start = max(npt - 1, 0)
    mask = np.zeros(len(targets), dtype=bool)
    mask[gen_start:gen_start + ngen + 1] = True
    return {
        "prompt_ids": [int(t) for t in prompt_ids],
        "gen_tokens": [int(t) for t in fed] + [int(im_end)],
        "targets": [int(t) for t in targets],
        "lrows": lrows.astype(np.float16),
        "nrows": nrows.astype(np.float16),
        "n_prompt": int(npt),
        "n_gen": int(ngen),
        "gen_start": int(gen_start),
        "loss_mask": mask,
        "n_prefill_ub": len(pre),
        "tokens": [int(t) for t in ids],
    }


def assert_alignment(expected, captured, context: str = "capture"):
    exp = [int(x) for x in expected]
    cap = [int(x) for x in captured]
    if exp != cap:
        n = min(len(exp), len(cap))
        first = next((i for i in range(n) if exp[i] != cap[i]), n)
        raise CaptureAlignmentError(
            "%s alignment mismatch at %d: expected %d tokens, captured %d; "
            "first diff idx=%d exp=%s cap=%s" %
            (context, first, len(exp), len(cap), first,
             exp[max(0, first - 2):first + 5],
             cap[max(0, first - 2):first + 5]))


def suffix_match(captured, expected) -> Optional[int]:
    """If captured is a suffix of expected return its start index else None."""
    cap = [int(x) for x in captured]
    exp = [int(x) for x in expected]
    if len(cap) > len(exp):
        return None
    if cap == exp[len(exp) - len(cap):]:
        return len(exp) - len(cap)
    return None


# CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("activs")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tokens", action="store_true")
    ap.add_argument("--n-prompt", type=int, default=None)
    args = ap.parse_args(argv)
    triples = read_triples(args.activs, args.offset)
    print("%s: %d ubatch triple(s) after offset %d" %
          (args.activs, len(triples), args.offset))
    for i, t in enumerate(triples):
        print("  [%3d] %-10s tokens=%4d l_out=%s norm=%s" %
              (i, t["lname"], len(t["tokens"]), t["lout"].shape,
               t["norm"].shape))
        if args.tokens:
            print("        tokens:", " ".join(str(x) for x in t["tokens"]))
    if args.n_prompt is not None:
        i, j = _find_prefill(triples, args.n_prompt)
        if i is None:
            print("no prefill of %d tokens found" % args.n_prompt)
            return 1
        print("prefill ubatches %d..%d, then %d decode step(s)" %
              (i, j, len(triples) - j - 1))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
