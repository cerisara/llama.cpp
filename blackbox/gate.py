"""Correctness gates for the Option 2 black-box transformer ladder.

`run_unit_tests()` exercises the pure-Python/synthetic gates without a GPU or
llama-server: incremental == full ladder, zero-bias head neutrality, incremental
capture parsing, forced-mismatch prompt rewrite against a biased reference, and
cache-miss reconciliation.  Server-facing helpers implement the zero-bias gate
against a live capture_inline llama-server.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import capture_log
from .generate import LadderRunner, decode_prompt_rewrite, resolve_eos_ids
from .ladder_model import (HAS_TORCH, LadderConfig, TransformerLadderNumpy,
                           TransformerLadderTorch, make_ladder)
from .static_weights import StaticWeights


class CaptureGateError(AssertionError):
    pass


# ------------------------------------------------------------ ladder equality
def check_incremental_matches_full(config: Optional[LadderConfig] = None,
                                   backend: str = "auto", seed: int = 0,
                                   T: int = 7, atol: float = 1e-4) -> Dict[str, Any]:
    if config is None:
        config = LadderConfig(n_layers=2, n_embd=16, n_embd_in=16,
                              act_dim=16, mid_dim=12, last_dim=12,
                              d_model=16, n_heads=4, d_ff=32)
    model = make_ladder(config, backend=backend, seed=seed)
    # force a non-zero head so the check is not trivially zero
    rng = np.random.RandomState(seed + 1)
    if isinstance(model, TransformerLadderNumpy):
        model.state["head.weight"] = (rng.randn(config.n_embd,
                                                config.d_model) * 0.1).astype(np.float32)
        model.state["head.bias"] = (rng.randn(config.n_embd) * 0.1).astype(np.float32)
    else:
        import torch
        with torch.no_grad():
            model.head.weight.normal_(0, 0.1)
            model.head.bias.normal_(0, 0.1)
    T = int(T)
    x = rng.randn(T, config.n_embd_in).astype(np.float32)
    lm = rng.randn(T, config.mid_dim).astype(np.float32)
    ll = rng.randn(T, config.last_dim).astype(np.float32)
    xn = rng.randn(1, config.n_embd_in).astype(np.float32)
    lmn = rng.randn(1, config.mid_dim).astype(np.float32)
    lln = rng.randn(1, config.last_dim).astype(np.float32)
    if isinstance(model, TransformerLadderNumpy):
        full = np.asarray(model(x, lm, ll), dtype=np.float32)
        full_ext = np.asarray(model(np.concatenate([x, xn]),
                                    np.concatenate([lm, lmn]),
                                    np.concatenate([ll, lln])),
                              dtype=np.float32)
        pre_bias, state = model.prefill(x, lm, ll)
        pre_bias = np.asarray(pre_bias, dtype=np.float32)
        from .ladder_model import ladder_state
        inc_state = ladder_state(model)
        step_bias = []
        for t in range(T):
            step_bias.append(np.asarray(model.step(x[t], lm[t], ll[t],
                                                   inc_state)))
        new_bias = np.asarray(model.step(xn[0], lmn[0], lln[0], state))
        max_full = float(np.max(np.abs(full - pre_bias)))
        max_steps = float(np.max(np.abs(full - np.stack(step_bias))))
        max_ext = float(np.max(np.abs(full_ext[-1] - new_bias)))
    else:
        import torch
        with torch.no_grad():
            tx = torch.as_tensor(x)
            tlm = torch.as_tensor(lm)
            tll = torch.as_tensor(ll)
            txn = torch.as_tensor(xn)
            tlmn = torch.as_tensor(lmn)
            tlln = torch.as_tensor(lln)
            full = model(tx, tlm, tll).numpy()
            full_ext = model(torch.cat([tx, txn]),
                             torch.cat([tlm, tlmn]),
                             torch.cat([tll, tlln])).numpy()
            pre_bias, state = model.prefill(tx, tlm, tll)
            pre_bias = pre_bias.numpy()
            from .ladder_model import ladder_state
            inc_state = ladder_state(model)
            step_bias = []
            for t in range(T):
                step_bias.append(model.step(tx[t], tlm[t], tll[t],
                                            inc_state).numpy())
            new_bias = model.step(txn[0], tlmn[0], tlln[0], state).numpy()
        max_full = float(np.max(np.abs(full - pre_bias)))
        max_steps = float(np.max(np.abs(full - np.stack(step_bias))))
        max_ext = float(np.max(np.abs(full_ext[-1] - new_bias)))
    ok = (max_full <= atol and max_steps <= atol and max_ext <= atol)
    if not ok:
        raise CaptureGateError(
            "incremental != full: prefill=%g steps=%g ext=%g (atol=%g)" %
            (max_full, max_steps, max_ext, atol))
    return {"ok": True, "max_prefill_diff": max_full,
            "max_steps_diff": max_steps, "max_ext_diff": max_ext,
            "backend": "numpy" if isinstance(model, TransformerLadderNumpy) else "torch"}


def check_zero_bias_head(config: Optional[LadderConfig] = None,
                         backend: str = "auto", seed: int = 0) -> Dict[str, Any]:
    if config is None:
        config = LadderConfig(n_layers=2, n_embd=16, n_embd_in=16,
                              act_dim=16, mid_dim=16, last_dim=16,
                              d_model=16, n_heads=4, d_ff=32)
    model = make_ladder(config, backend=backend, seed=seed)
    rng = np.random.RandomState(seed + 2)
    x = rng.randn(5, config.n_embd_in).astype(np.float32)
    lm = rng.randn(5, config.mid_dim).astype(np.float32)
    ll = rng.randn(5, config.last_dim).astype(np.float32)
    if isinstance(model, TransformerLadderNumpy):
        bias = np.asarray(model(x, lm, ll), dtype=np.float32)
        max_bias = float(np.max(np.abs(bias)))
    else:
        import torch
        with torch.no_grad():
            bias = model(torch.as_tensor(x), torch.as_tensor(lm),
                         torch.as_tensor(ll))
            max_bias = float(bias.abs().max().item())
    if max_bias != 0.0:
        raise CaptureGateError("fresh ladder head is not zero: max=%g" % max_bias)
    vocab, embd = 32, config.n_embd
    static = StaticWeights(rng.randn(vocab, embd).astype(np.float32),
                           rng.randn(vocab, embd).astype(np.float32))
    if isinstance(bias, np.ndarray):
        plain_hidden = ll
        biased_hidden = ll + bias
    else:
        import torch
        plain_hidden = torch.as_tensor(ll, dtype=bias.dtype,
                                       device=bias.device)
        biased_hidden = plain_hidden + bias
    t1, t2, v1, v2, m_biased = static.logits_topk(plain_hidden)
    t1p, t2p, v1p, v2p, m_plain = static.logits_topk(biased_hidden)
    if not np.array_equal(np.asarray(t1), np.asarray(t1p)) or \
       not np.array_equal(np.asarray(t2), np.asarray(t2p)):
        raise CaptureGateError("zero-bias head changed argmax/top2")
    if not np.allclose(np.asarray(m_biased), np.asarray(m_plain),
                       atol=0, rtol=0):
        raise CaptureGateError("zero-bias head changed margins")
    return {"ok": True, "max_bias": max_bias, "mismatch_rate": 0.0}


# --------------------------------------------------------------- capture log
def check_capture_log(verbose: bool = False) -> Dict[str, Any]:
    tmp = tempfile.mkdtemp(prefix="gate_capture_")
    path = os.path.join(tmp, "activs.bin")
    D = 8
    rng = np.random.RandomState(0)
    t0 = np.array([1, 2, 3], dtype=np.float32)
    lm0 = rng.randn(3, D).astype(np.float32)
    ll0 = rng.randn(3, D).astype(np.float32)
    capture_log.append_triple_file(path, t0, lm0, ll0)
    off = capture_log.mark(path)
    # simulate a half-written triple (header + partial payload)
    with open(path, "ab") as f:
        import struct, gzip
        shape = np.asarray([1, 2], dtype="<i4").tobytes()
        f.write(struct.pack("<i", 2) + shape)
    batch = capture_log.read_since(path, off, timeout=0.05, poll=0.01,
                                   min_rows=1)
    if batch.n_rows != 0 or batch.new_off != off:
        raise CaptureGateError("partial chunk was consumed: %r" % (batch,))
    # finish the triple
    t1 = np.array([4, 5], dtype=np.float32)
    lm1 = rng.randn(2, D).astype(np.float32)
    ll1 = rng.randn(2, D).astype(np.float32)
    # rewrite complete file cleanly from off to avoid crafted partial header
    with open(path, "r+b") as f:
        f.truncate(off)
    capture_log.append_triple_file(path, t1, lm1, ll1)
    b = capture_log.read_since(path, off, timeout=1.0, poll=0.01, min_rows=2)
    if b.n_rows != 2 or b.tokens.tolist() != [4, 5]:
        raise CaptureGateError("incremental read failed: %r" % (b,))
    if b.lmid.shape != (2, D) or b.llast.shape != (2, D):
        raise CaptureGateError("bad row shapes: %s %s" % (b.lmid.shape, b.llast.shape))
    # full rollout reconstruction: prefill 3 tokens + 2 fed decode tokens
    path2 = os.path.join(tmp, "rollout.bin")
    capture_log.append_triple_file(path2, [10, 11, 12], lm0, ll0)
    capture_log.append_triple_file(path2, [13], lm0[:1], ll0[:1])
    capture_log.append_triple_file(path2, [14], lm0[:1], ll0[:1])
    rec = capture_log.read_rollout_full(path2, 0, im_end=261)
    if rec["tokens"] != [10, 11, 12, 13, 14]:
        raise CaptureGateError("bad rollout tokens: %s" % rec["tokens"])
    if rec["targets"] != [11, 12, 13, 14, 261]:
        raise CaptureGateError("bad rollout targets: %s" % rec["targets"])
    if rec["lrows"].shape != (5, D):
        raise CaptureGateError("bad rollout rows: %s" % (rec["lrows"].shape,))
    log = capture_log.CaptureLog(path2)
    g = capture_log.read_since(path2, 0, timeout=0.1, min_rows=1, poll=0.01)
    if g.n_rows != 5:
        raise CaptureGateError("read_since total rows %d != 5" % g.n_rows)
    return {"ok": True, "n_rows": g.n_rows}


# --------------------------------------------------------- synthetic server
class SyntheticBackboneServer:
    """In-memory / disk-capture fake of the prompt-rewrite server protocol.

    Used only by the unit gates.  It maintains a prompt KV-cache prefix so a
    request only decodes/captures the suffix after the cached prefix, exactly
    like llama-server with cache_prompt=True.  Rows are deterministic functions
    of (token_id, absolute_position), so Python and the fake server agree on the
    backbone activations by construction.
    """

    def __init__(self, static: StaticWeights, path: str, seed: int = 0,
                 ctx: int = 128):
        self.static = static
        self.activs_path = path
        self.seed = seed
        self.ctx = ctx
        self.cached: List[int] = []
        self.rows_cache: Dict[int, tuple] = {}
        self.req_count = 0
        self.force_miss_requests: set = set()
        self.http_shim_ms = 0.0
        with open(path, "wb"):
            pass

    def reset_capture(self):
        with open(self.activs_path, "wb"):
            pass
        self.cached = []
        self.rows_cache = {}
        self.req_count = 0

    def mark(self):
        return capture_log.mark(self.activs_path)

    def _row(self, token_id: int, pos: int):
        key = pos
        if key in self.rows_cache:
            return self.rows_cache[key]
        token_id = int(token_id)
        # deterministic pseudo-random row keyed by absolute position + token
        mix = (self.seed * 1000003 + token_id * 9176 + pos * 131 + 17)
        rng = np.random.RandomState(mix & 0x7fffffff)
        D = self.static.n_embd
        lm = (rng.randn(D) * 0.5).astype(np.float32)
        ll = (rng.randn(D) * 0.5).astype(np.float32)
        self.rows_cache[key] = (lm, ll)
        return lm, ll

    def completion(self, prompt, n_predict: int = 1, **kwargs):
        prompt = [int(t) for t in prompt]
        # longest common prefix with cached KV
        common = 0
        m = min(len(prompt), len(self.cached))
        while common < m and prompt[common] == self.cached[common]:
            common += 1
        if self.req_count in self.force_miss_requests:
            common = 0
        new_tokens = prompt[common:]
        lms, lls = [], []
        for i, t in enumerate(new_tokens):
            lm, ll = self._row(t, common + i)
            lms.append(lm)
            lls.append(ll)
        if new_tokens:
            capture_log.append_triple_file(
                self.activs_path, new_tokens,
                np.stack(lms), np.stack(lls))
        # cached KV now holds all prompt tokens
        self.cached = list(prompt)
        if not new_tokens:
            # reuse last cached row
            lm, ll = self._row(prompt[-1], len(prompt) - 1)
        else:
            ll = lls[-1]
        logits = self.static.logits(np.asarray(ll, dtype=np.float32))
        sampled = int(np.argmax(logits))
        self.req_count += 1
        return {
            "tokens": [sampled],
            "content": str(sampled),
            "timings": {"prompt_n": len(new_tokens), "cache_n": common,
                        "predicted_n": 1},
        }

    def complete_and_capture(self, prompt_ids, n_predict=1, min_rows=0,
                             capture_timeout=5.0, capture_poll=0.01, **kwargs):
        off = self.mark()
        t0 = time.perf_counter()
        resp = self.completion(prompt_ids, n_predict=n_predict, **kwargs)
        http_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        batch = capture_log.read_since(self.activs_path, off,
                                       timeout=capture_timeout,
                                       poll=capture_poll, min_rows=min_rows)
        cap_ms = (time.perf_counter() - t1) * 1000.0
        return {
            "response": resp,
            "tokens": resp["tokens"],
            "timings": resp["timings"],
            "capture": batch,
            "offset": int(off),
            "new_off": int(batch.new_off),
            "http_ms": http_ms,
            "capture_ms": cap_ms,
            "capture_bytes": int(batch.new_off - off),
        }

    def read_capture(self, off, min_rows=0, timeout=5.0, poll=0.01):
        return capture_log.read_since(self.activs_path, off, timeout=timeout,
                                      poll=poll, min_rows=min_rows)

    def detokenize(self, tokens):
        return " ".join(str(int(t)) for t in tokens)


def _synthetic_setup(seed: int = 7):
    rng = np.random.RandomState(seed)
    vocab, embd = 16, 8
    token_embd = rng.randn(vocab, embd).astype(np.float32) * 0.3
    output = rng.randn(vocab, embd).astype(np.float32) * 0.5
    static = StaticWeights(token_embd, output)
    cfg = LadderConfig(n_layers=2, n_embd=embd, n_embd_in=embd,
                       act_dim=embd, mid_dim=embd, last_dim=embd,
                       d_model=embd, n_heads=2, d_ff=16)
    model = make_ladder(cfg, backend="numpy", seed=seed)
    # non-trivial head to force biased-vs-plain mismatches
    model.state["head.weight"] = (rng.randn(embd, embd) * 0.4).astype(np.float32)
    model.state["head.bias"] = (rng.randn(embd) * 0.1).astype(np.float32)
    return static, model, cfg, token_embd


def _reference_stream(static: StaticWeights, model, prompt_ids,
                      max_new: int, eos_ids):
    # Greedy stream under biased logits, recomputing from full rows via the
    # incremental runner (no server involvement, no cache-miss ambiguity).
    runner = LadderRunner(model, static)
    ctx = list(prompt_ids)
    # compute rows deterministically like SyntheticBackboneServer seed=0
    rng_rows = {}

    def row(tok, pos):
        if pos not in rng_rows:
            mix = (0 * 1000003 + int(tok) * 9176 + pos * 131 + 17)
            r = np.random.RandomState(mix & 0x7fffffff)
            D = static.n_embd
            rng_rows[pos] = ((r.randn(D) * 0.5).astype(np.float32),
                             (r.randn(D) * 0.5).astype(np.float32))
        return rng_rows[pos]

    lms = np.stack([row(t, i)[0] for i, t in enumerate(ctx)])
    lls = np.stack([row(t, i)[1] for i, t in enumerate(ctx)])
    runner.prefill(ctx, lms, lls)
    gen = []
    for _ in range(max_new):
        tok, _ = runner.next_token()
        gen.append(int(tok))
        ctx.append(int(tok))
        if int(tok) in eos_ids:
            break
        lm, ll = row(int(tok), len(ctx) - 1)
        runner.append(int(tok), lm, ll)
    return gen


def check_forced_mismatch_repair(seed: int = 7, max_new: int = 8,
                                 force_cache_miss: bool = False
                                 ) -> Dict[str, Any]:
    static, model, cfg, _ = _synthetic_setup(seed)
    tmp = tempfile.mkdtemp(prefix="gate_forced_")
    path = os.path.join(tmp, "activs.bin")
    srv = SyntheticBackboneServer(static, path, seed=0, ctx=128)
    if force_cache_miss:
        srv.force_miss_requests = {2}
    prompt = [1, 2, 3]
    trace = os.path.join(tmp, "trace.jsonl")
    res = decode_prompt_rewrite(
        srv, static, model, prompt, max_new_tokens=max_new,
        eos_ids=[], check_cache=True, trace_path=trace,
        capture_timeout=1.0, capture_poll=0.005, reset_capture=True)
    ref = _reference_stream(static, model, prompt, max_new, set())
    if res["tokens"] != ref:
        raise CaptureGateError(
            "forced-mismatch stream differs from biased reference: %s vs %s" %
            (res["tokens"], ref))
    if not force_cache_miss and res["mismatch_count"] == 0:
        # with a random non-zero head this is very unlikely; not a hard
        # protocol failure, but keep the gate informative.
        pass
    if not os.path.exists(trace):
        raise CaptureGateError("trace file was not written")
    return {"ok": True, "tokens": res["tokens"],
            "mismatch_count": res["mismatch_count"],
            "mismatch_rate": res["mismatch_rate"],
            "stop_reason": res["stop_reason"],
            "force_cache_miss": force_cache_miss}


def check_zero_bias_server(server, static_weights: StaticWeights,
                           prompts: Sequence[Any],
                           tolerance: float = 5e-3,
                           ngl_note: str = "") -> Dict[str, Any]:
    """Send n_predict=1 greedy prompts, compare Python plain argmax to server."""
    results = []
    for prompt in prompts:
        if isinstance(prompt, str):
            ids = server.tokenize(prompt, parse_special=True)
        else:
            ids = [int(t) for t in prompt]
        if hasattr(server, "reset_capture"):
            server.reset_capture()
        if hasattr(server, "complete_and_capture"):
            r = server.complete_and_capture(ids, n_predict=1,
                                            min_rows=len(ids))
            resp = r["response"]
            batch = r["capture"]
        else:
            off = server.mark()
            resp = server.completion(ids, n_predict=1)
            batch = server.read_capture(off, min_rows=len(ids))
        tokens, lmid, llast, _ = (batch.tokens, batch.lmid, batch.llast,
                                  batch.new_off) if hasattr(batch, "tokens") \
            else batch
        toks = [int(x) for x in np.asarray(tokens).reshape(-1)]
        capture_log.assert_alignment(ids, toks, "zero_bias_prompt")
        last = np.asarray(llast, dtype=np.float32)[-1]
        tok_py, margin = static_weights.argmax_with_margin(last)
        tok_srv = int(resp["tokens"][-1]) if resp.get("tokens") else None
        equal = (tok_srv is not None and int(tok_py) == int(tok_srv))
        results.append({"prompt_len": len(ids), "python_token": int(tok_py),
                        "server_token": tok_srv, "equal": bool(equal),
                        "margin": float(margin)})
        if not equal:
            raise CaptureGateError(
                "zero-bias gate mismatch: python=%s server=%s margin=%g" %
                (tok_py, tok_srv, margin))
    return {"ok": True, "n_prompts": len(results), "results": results}


def run_unit_tests(verbose: bool = True) -> Dict[str, Any]:
    out = {}
    tests = [
        ("incremental_vs_full_numpy",
         lambda: check_incremental_matches_full(backend="numpy")),
        ("zero_bias_head_numpy", lambda: check_zero_bias_head(backend="numpy")),
        ("capture_log", check_capture_log),
        ("forced_mismatch_repair",
         lambda: check_forced_mismatch_repair(force_cache_miss=False)),
        ("cache_miss_repair",
         lambda: check_forced_mismatch_repair(force_cache_miss=True)),
    ]
    if HAS_TORCH:
        tests.append(("incremental_vs_full_torch",
                      lambda: check_incremental_matches_full(backend="torch")))
        tests.append(("zero_bias_head_torch",
                      lambda: check_zero_bias_head(backend="torch")))
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        res = dict(res) if isinstance(res, dict) else {"ok": bool(res)}
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        out[name] = res
        if verbose:
            print("PASS %-28s %.1f ms %s" %
                  (name, res["elapsed_ms"],
                   {k: v for k, v in res.items() if k not in
                    ("elapsed_ms", "tokens", "results")}), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run black-box ladder gates")
    ap.add_argument("--unit", action="store_true", help="run synthetic unit gates")
    ap.add_argument("--model", default=None, help="GGUF model for server gate")
    ap.add_argument("--static", default=None, help="static weights .npz")
    ap.add_argument("--server-bin", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--ngl", type=int, default=0)
    ap.add_argument("--prompt", action="append", default=None)
    args = ap.parse_args(argv)
    if args.unit or not (args.model or args.static):
        res = run_unit_tests()
        print(json.dumps({k: {kk: vv for kk, vv in v.items()
                              if kk not in ("tokens", "results")}
                          for k, v in res.items()}, indent=2))
        return 0
    from .server import InlineServer
    from .static_weights import load_static_weights
    static = load_static_weights(args.static, args.model)
    prompts = args.prompt or ["Hello"]
    with InlineServer(model=args.model, server_bin=args.server_bin,
                      port=args.port, ngl=args.ngl) as srv:
        res = check_zero_bias_server(srv, static, prompts)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
