#!/usr/bin/env python3
"""capture_inline.py -- read the activations file written *during generation* by
llama-server when `CAPTURE_ACTIVS=<path>` is set (branch `capture_inline`).

This replaces the two-stage pipeline (generate with the fast graph server, then
teacher-force the token sequence through the python `xllamacpp.py` callback
server to get the rows): the rows are now dumped by llama.cpp itself, right
after each `llama_decode()`, with **no eval callback, no shared memory and no
python** on the generation path.

On-disk format: byte-identical to `xllamacpp.py:ActivsSaver` (the format read by
`b0.py:ChunkReader`, `ladder/train.py` and `ladder/read_activs.py`):

    int32 ndim, int32 shape[ndim], int32 len(name), name bytes,
    int64 len(gzip), gzip(f32 data)

Every `llama_decode()` ubatch appends a triple of chunks:

    "inp_tokens"   (1, n)            token ids fed to the model
    "l_out-<K>"    (n, n_embd)       block-K output rows   (K = LADDER_LAYER, 19)
    "result_norm"  (n, n_embd)       final norm rows, BEFORE the ladder injection

A served rollout therefore looks like

    [prefill: one or MORE ubatches, llama-server may split the prompt]
    [decode t0] [decode t1] ... [decode t_{d-1}]     # d = tokens decoded

and `rows[npt-1:]` (npt = prompt length) are the rows that produced the
generated tokens, exactly the slice `b0.py:capture_rollout()` keeps. Note that
the last sampled token is never decoded, so the number of rows equals the number
of tokens returned by /completion -- which is why the server must be run without
the `<|im_end|>` stop string: with it, `<|im_end|>` is cut off the returned
tokens and the row predicting it would be missing.

Usage as a library (drop-in replacement for CaptureServer + capture_rollout):

    import capture_inline as ci
    off = ci.mark(ACTIVS)                    # BEFORE sending the request
    j   = POST /completion {... "stop": ["<|im_start|>"]}   # no im_end stop!
    rec = ci.read_rollout(ACTIVS, off, n_prompt, j["tokens"])
    # rec = {prompt_ids, gen_tokens, targets, lrows, nrows, n_gen}

Usage from the CLI (inspection / sanity checks):

    python3 capture_inline.py FILE.bin --tokens        # dump every ubatch
    python3 capture_inline.py FILE.bin --n-prompt 72   # rebuild rollout #1
"""
import argparse
import gzip
import os
import sys

import numpy as np

IM_END = 261   # Luciole <|im_end|>


# --------------------------------------------------------------- low level
def mark(path):
    """Current end-of-file offset: call this right before a request."""
    return os.path.getsize(path) if os.path.exists(path) else 0


def read_chunks(path, offset=0):
    """Yield (name, array) for every complete chunk appended after `offset`.

    Stops silently on a partial chunk (the writer may still be flushing)."""
    with open(path, "rb") as f:
        f.seek(offset)
        while True:
            head = f.read(4)
            if len(head) < 4:
                return
            ndim = int(np.frombuffer(head, "<i4")[0])
            if ndim < 1 or ndim > 4:
                raise RuntimeError("bad ndim %d at offset %d" % (ndim, f.tell()))
            raw = f.read(4 * ndim)
            if len(raw) < 4 * ndim:
                return
            shape = np.frombuffer(raw, "<i4").tolist()
            raw = f.read(4)
            if len(raw) < 4:
                return
            nl = int(np.frombuffer(raw, "<i4")[0])
            name = f.read(nl)
            if len(name) < nl:
                return
            raw = f.read(8)
            if len(raw) < 8:
                return
            nb = int(np.frombuffer(raw, "<i8")[0])
            comp = f.read(nb)
            if len(comp) < nb:
                return
            data = np.frombuffer(gzip.decompress(comp), "<f4").reshape(shape)
            yield name.decode("ascii", errors="replace"), data.copy()


def read_triples(path, offset=0):
    """Group the chunks into decode-ubatch triples (tokens, l_out, result_norm)."""
    out, cur = [], {}
    for name, arr in read_chunks(path, offset):
        cur[name] = arr
        if "inp_tokens" in cur and "result_norm" in cur and \
           any(k.startswith("l_out-") for k in cur):
            lname = next(k for k in cur if k.startswith("l_out-"))
            out.append({
                "tokens": cur["inp_tokens"].reshape(-1).astype(np.int64),
                "lout":   cur[lname],
                "norm":   cur["result_norm"],
                "lname":  lname,
            })
            cur = {}
    return out


def _find_prefill(triples, n_prompt):
    """Index range [i, j] of the ubatches whose token counts sum to n_prompt.

    llama-server may split the prompt over several ubatches (typically n-4 then
    4) and may decode a few dummy tokens before it, so neither the first nor the
    last triple is guaranteed to be the prefill."""
    for i in range(len(triples)):
        s = 0
        for j in range(i, len(triples)):
            s += len(triples[j]["tokens"])
            if s == n_prompt:
                return i, j
            if s > n_prompt:
                break
    return None, None


# ------------------------------------------------------------------ rollout
def read_rollout(path, offset, n_prompt, gen_tokens, im_end=IM_END):
    """Rebuild one rollout from the chunks appended after `offset`.

    n_prompt    : length of the prompt as tokenized by the server
                  (`len(POST /tokenize)` or b0.py's tok_ids()).
    gen_tokens  : the `tokens` returned by /completion for this request, i.e.
                  the generated ids INCLUDING `<|im_end|>` when the server was
                  allowed to stop on EOS (do not pass a `<|im_end|>` stop
                  string, or the last row is lost -- see the module docstring).

    Returns the same fields as b0.py's capture_rollout():
      prompt_ids : list[int]        n_prompt ids
      gen_tokens : list[int]        the generated ids (= targets)
      targets    : list[int]        what the rows predict (== gen_tokens)
      lrows      : (len(targets), n_embd) float16   block-K rows
      nrows      : (len(targets), n_embd) float16   result_norm rows
      n_gen      : len(targets) - 1 (rows used by --feat mid-seq, = #tokens
                                    without the final im_end, as before)
      n_prefill_ub: number of ubatches the prompt was split into
    """
    triples = read_triples(path, offset)
    if not triples:
        raise RuntimeError("no chunks appended since offset %d" % offset)

    i, j = _find_prefill(triples, n_prompt)
    if i is None:
        raise RuntimeError("no run of ubatches sums to n_prompt=%d (have %s)"
                           % (n_prompt, [len(t["tokens"]) for t in triples]))
    pre = triples[i:j + 1]
    dec = triples[j + 1:]

    prompt_ids = np.concatenate([t["tokens"] for t in pre]).astype(np.int64)
    decoded    = [int(t["tokens"][0]) for t in dec]
    lrows = np.concatenate([t["lout"] for t in pre + dec], axis=0)[n_prompt - 1:]
    nrows = np.concatenate([t["norm"] for t in pre + dec], axis=0)[n_prompt - 1:]

    gen = [int(t) for t in gen_tokens]
    if len(lrows) != len(gen):
        raise RuntimeError("row/token mismatch: %d rows, %d returned tokens "
                           "(prompt split %s)" % (len(lrows), len(gen),
                                                  [len(t["tokens"]) for t in pre]))
    if decoded != gen[:-1]:
        raise RuntimeError("decoded ubatch ids != returned tokens[:-1]")
    return {
        "prompt_ids":    [int(t) for t in prompt_ids],
        "gen_tokens":    gen,
        "targets":       gen,
        "lrows":         lrows.astype(np.float16),
        "nrows":         nrows.astype(np.float16),
        "n_gen":         len(gen) - 1,
        "n_prefill_ub":  len(pre),
    }


# ------------------------------------------------- full-sequence rollout
def read_rollout_full(path, offset=0, im_end=IM_END):
    """Rebuild one rollout from the chunks appended after `offset`, using ONLY
    the token ids the C++ capture wrote for each ubatch (`inp_tokens`): no
    /tokenize call, no /completion `tokens` array.

    llama-server decodes a 2-token all-zero probe for the graph reservation
    once at startup; that triple is dropped.  The prompt is every ubatch up to
    the LAST ubatch with more than one token (the server splits the prompt into
    n-4 then 4); the decode ubatches hold exactly one token each and are the
    generated tokens that were fed back, i.e. all but the final <|im_end|>
    (which is sampled but never decoded).

    Returns the WHOLE sequence (prompt + generated), so the ladder can attend
    over the question:
      prompt_ids : (npt,)          prompt ids (from the callback)
      gen_tokens : (n_gen+1,)      fed-back tokens + im_end
      targets    : (npt+n_gen,)    ids[1:] + [im_end]  (one per row)
      lrows      : (npt+n_gen, d)  ALL l_out-19 rows (prompt + decode)
      nrows      : (npt+n_gen, d)  ALL result_norm rows (prompt + decode)
      n_prompt   : npt
      n_gen      : n_gen           generated tokens excluding im_end
      gen_start  : npt-1           first row that predicts a generated token
      loss_mask  : (npt+n_gen,)    True on the n_gen+1 generated rows
    """
    triples = read_triples(path, offset)
    if not triples:
        raise RuntimeError("no chunks appended since offset %d" % offset)
    # drop the graph-reservation probe (all-zero, <=2 tokens, once per server)
    triples = [t for t in triples
               if not (len(t["tokens"]) <= 2
                       and int(np.abs(t["tokens"]).sum()) == 0)]
    if not triples:
        raise RuntimeError("only the graph-reservation probe since offset %d"
                           % offset)
    # the prefill ends at the LAST ubatch with >1 token; every later ubatch is
    # a single fed-back generated token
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
        raise RuntimeError("row/target mismatch: %d rows, %d targets "
                           "(prefill ubatches %s)"
                           % (len(lrows), len(targets),
                              [len(t["tokens"]) for t in pre]))
    gen_start = max(npt - 1, 0)
    mask = np.zeros(len(targets), dtype=bool)
    mask[gen_start:gen_start + ngen + 1] = True
    return {
        "prompt_ids": [int(t) for t in prompt_ids],
        "gen_tokens": [int(t) for t in fed] + [int(im_end)],
        "targets":    [int(t) for t in targets],
        "lrows":      lrows.astype(np.float16),
        "nrows":      nrows.astype(np.float16),
        "n_prompt":   int(npt),
        "n_gen":      int(ngen),
        "gen_start":  int(gen_start),
        "loss_mask":  mask,
        "n_prefill_ub": len(pre),
    }


# --------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("activs", help="activations file written with CAPTURE_ACTIVS")
    ap.add_argument("--offset", type=int, default=0, help="start offset (default 0)")
    ap.add_argument("--tokens", action="store_true", help="print the token ids of each triple")
    ap.add_argument("--n-prompt", type=int, default=None,
                    help="prompt length of the first rollout to rebuild")
    args = ap.parse_args()

    triples = read_triples(args.activs, args.offset)
    print("%s: %d ubatch triple(s) after offset %d"
          % (args.activs, len(triples), args.offset))
    for i, t in enumerate(triples):
        print("  [%3d] %-10s tokens=%4d  l_out=%s  norm=%s"
              % (i, t["lname"], len(t["tokens"]), t["lout"].shape, t["norm"].shape))
        if args.tokens:
            print("        tokens:", " ".join(str(x) for x in t["tokens"]))

    if args.n_prompt is not None:
        i, j = _find_prefill(triples, args.n_prompt)
        if i is None:
            print("no prefill of %d tokens found" % args.n_prompt)
            return 1
        pre = triples[i:j + 1]
        dec = triples[j + 1:]
        print("prefill: ubatches %d..%d (%s tokens), then %d decode step(s)"
              % (i, j, [len(t["tokens"]) for t in pre], len(dec)))
        print("prompt_ids:", " ".join(str(x) for x in
                                      np.concatenate([t["tokens"] for t in pre])))
        print("decoded   :", " ".join(str(int(t["tokens"][0])) for t in dec))
        rows = np.concatenate([t["lout"] for t in pre + dec])[args.n_prompt - 1:]
        print("rows that produced the generated tokens: %d (incl. the im_end row: %s)"
              % (len(rows), "yes" if len(rows) == len(dec) + 1 else "no"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
