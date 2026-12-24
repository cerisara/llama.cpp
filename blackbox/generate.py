"""Option 2 black-box prompt-rewrite decoder with the transformer ladder.

One-token-at-a-time loop over llama-server /completion with prefix caching:
every request decodes only the newly accepted token, the ladder bias is computed
in Python from the captured activation row, and the accepted token is always the
biased argmax y'.  A differing server-sampled y is telemetry only: y was never
decoded into the KV cache, so no extra backbone forward pass is needed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import capture_log
from . import ladder_model
from .ladder_model import (LadderConfig, TransformerLadderNumpy,
                           TransformerLadderTorch, load_ladder,
                           save_ladder)
from .static_weights import StaticWeights, load_static_weights

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _is_torch_model(model) -> bool:
    return (TransformerLadderTorch is not None and
            isinstance(model, TransformerLadderTorch))


class LadderRunner:
    """Stateful incremental ladder + frozen LM head for one sequence."""

    def __init__(self, ladder, static_weights: StaticWeights, device=None):
        self.ladder = ladder
        self.static = static_weights
        self.is_torch = _is_torch_model(ladder)
        if self.is_torch:
            param = next(ladder.parameters())
            self.device = device or param.device
            self.dtype = param.dtype
            self.ladder.to(self.device)
        else:
            self.device = device or "cpu"
            self.dtype = np.float32
        cfg = ladder.config
        if cfg.n_embd != static_weights.n_embd:
            raise ValueError("ladder n_embd=%d != static n_embd=%d" %
                             (cfg.n_embd, static_weights.n_embd))
        if cfg.n_embd_in != static_weights.n_embd:
            raise ValueError("ladder n_embd_in=%d != token_embd dim=%d" %
                             (cfg.n_embd_in, static_weights.n_embd))
        self.state = None
        self.last_bias = None
        self.last_llast = None
        self.pos = 0

    def _to_backend(self, arr):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
        if self.is_torch:
            return torch.as_tensor(a, dtype=self.dtype, device=self.device)
        return a

    def reset(self):
        self.state = None
        self.last_bias = None
        self.last_llast = None
        self.pos = 0

    def _validate_rows(self, token_ids, lmid, llast):
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        lm = np.asarray(lmid, dtype=np.float32)
        ll = np.asarray(llast, dtype=np.float32)
        if lm.ndim == 1:
            lm = lm[None]
        if ll.ndim == 1:
            ll = ll[None]
        cfg = self.ladder.config
        if lm.shape != (len(ids), cfg.mid_dim):
            raise ValueError("lmid shape %s != (%d, %d)" %
                             (lm.shape, len(ids), cfg.mid_dim))
        if ll.shape != (len(ids), cfg.last_dim):
            raise ValueError("llast shape %s != (%d, %d)" %
                             (ll.shape, len(ids), cfg.last_dim))
        if len(ids) == 0:
            raise ValueError("empty sequence")
        return ids, lm, ll

    def prefill(self, token_ids, lmid, llast):
        ids, lm, ll = self._validate_rows(token_ids, lmid, llast)
        embs = self.static.embed_float32(ids)
        if self.is_torch:
            with torch.no_grad():
                bias, state = self.ladder.prefill(
                    self._to_backend(embs), self._to_backend(lm),
                    self._to_backend(ll))
            self.state = state
            self.last_bias = bias[-1].detach()
        else:
            bias, state = self.ladder.prefill(embs, lm, ll)
            self.state = state
            self.last_bias = np.asarray(bias[-1], dtype=np.float32)
        self.last_llast = ll[-1].astype(np.float32, copy=True)
        self.pos = len(ids)
        return bias

    def append(self, token_id: int, lmid_row, llast_row):
        if self.state is None:
            raise RuntimeError("prefill() must be called before append()")
        cfg = self.ladder.config
        lm = np.asarray(lmid_row, dtype=np.float32).reshape(-1)
        ll = np.asarray(llast_row, dtype=np.float32).reshape(-1)
        if lm.shape != (cfg.mid_dim,):
            raise ValueError("lmid row shape %s != (%d,)" % (lm.shape, cfg.mid_dim))
        if ll.shape != (cfg.last_dim,):
            raise ValueError("llast row shape %s != (%d,)" % (ll.shape, cfg.last_dim))
        x = self.static.embed_float32([int(token_id)])[0]
        if self.is_torch:
            with torch.no_grad():
                bias = self.ladder.step(
                    self._to_backend(x), self._to_backend(lm),
                    self._to_backend(ll), self.state)
            self.last_bias = bias.detach()
        else:
            bias = self.ladder.step(x, lm, ll, self.state)
            self.last_bias = np.asarray(bias, dtype=np.float32)
        self.last_llast = ll.copy()
        self.pos += 1
        return bias

    @property
    def bias_last(self):
        return self.last_bias

    def next_token(self):
        if self.last_bias is None or self.last_llast is None:
            raise RuntimeError("no ladder bias available")
        if self.is_torch:
            hidden = (self._to_backend(self.last_llast) + self.last_bias)
            t1, t2, v1, v2, margin = self.static.logits_topk(hidden)
            tok = int(t1.item()) if hasattr(t1, "item") else int(t1)
            m = float(margin.item()) if hasattr(margin, "item") else float(margin)
            return tok, m
        hidden = self.last_llast + self.last_bias
        tok, margin = self.static.argmax_with_margin(hidden)
        return int(tok), float(margin)


def _unpack_batch(batch):
    if hasattr(batch, "tokens"):
        tokens = batch.tokens
        lmid = batch.lmid
        llast = batch.llast
        new_off = batch.new_off
        triples = getattr(batch, "triples", None)
    else:
        tokens, lmid, llast, new_off = batch
        triples = None
    if triples:
        triples = capture_log.filter_dummy_triples(triples)
        if not triples:
            return (np.zeros((0,), dtype=np.int64),
                    np.zeros((0, 0), dtype=np.float32),
                    np.zeros((0, 0), dtype=np.float32), int(new_off))
        tokens, lmid, llast = capture_log.triples_to_sequence(
            triples, drop_dummy=False)
    return (np.asarray(tokens, dtype=np.int64),
            np.asarray(lmid, dtype=np.float32),
            np.asarray(llast, dtype=np.float32), int(new_off))


def _server_mark(server) -> int:
    if hasattr(server, "mark"):
        return int(server.mark())
    off = getattr(server, "capture", None)
    if off is not None and hasattr(off, "mark"):
        return int(off.mark())
    path = getattr(server, "activs_path", None)
    if path:
        return capture_log.mark(path)
    return 0


def _server_read_capture(server, off, min_rows, timeout, poll):
    if hasattr(server, "read_capture"):
        return server.read_capture(off, min_rows=min_rows,
                                   timeout=timeout, poll=poll)
    path = getattr(server, "activs_path", None)
    if path is None and hasattr(server, "capture"):
        path = getattr(server.capture, "path", None)
    if path is None:
        raise RuntimeError("server object does not expose capture access")
    return capture_log.read_since(path, off, timeout=timeout, poll=poll,
                                  min_rows=min_rows)


def _request_and_capture(server, prompt_ids, min_rows, capture_timeout,
                         capture_poll, completion_kwargs=None):
    completion_kwargs = dict(completion_kwargs or {})
    if hasattr(server, "complete_and_capture"):
        try:
            res = server.complete_and_capture(
                prompt_ids, n_predict=1, min_rows=min_rows,
                capture_timeout=capture_timeout, capture_poll=capture_poll,
                **completion_kwargs)
        except TypeError:
            res = server.complete_and_capture(prompt_ids, n_predict=1,
                                              **completion_kwargs)
        resp = res.get("response", res)
        batch = res.get("capture", res.get("batch"))
        return resp, batch, float(res.get("http_ms", 0.0)), \
            float(res.get("capture_ms", 0.0)), int(res.get("capture_bytes",
                                                           max(0, _batch_off(batch) - _batch_oldoff(res))))
    off = _server_mark(server)
    t0 = time.perf_counter()
    resp = server.completion(prompt_ids, n_predict=1, **completion_kwargs)
    http_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    batch = _server_read_capture(server, off, min_rows,
                                 capture_timeout, capture_poll)
    cap_ms = (time.perf_counter() - t1) * 1000.0
    new_off = _batch_off(batch)
    return resp, batch, http_ms, cap_ms, max(0, new_off - off)


def _batch_off(batch):
    if hasattr(batch, "new_off"):
        return int(batch.new_off)
    try:
        return int(batch[3])
    except Exception:
        return 0


def _batch_oldoff(res):
    return int(res.get("offset", res.get("new_off", 0)))


def _response_token(resp):
    if not resp:
        return None
    toks = resp.get("tokens")
    if toks is None:
        toks = resp.get("token_ids")
    if not toks:
        return None
    if isinstance(toks, (int, np.integer)):
        return int(toks)
    return int(toks[-1])


def _timing_fields(timings):
    if not isinstance(timings, dict):
        return None, None
    prompt_n = timings.get("prompt_n")
    cache_n = timings.get("cache_n")
    if prompt_n is None:
        # some server versions nest or rename; keep graceful
        prompt_n = timings.get("n_prompt_tokens")
    return prompt_n, cache_n


def resolve_eos_ids(static_weights: StaticWeights, eos_ids=None,
                    fallback_luciole: bool = True) -> set:
    if eos_ids is not None:
        if isinstance(eos_ids, (int, np.integer)):
            return {int(eos_ids)}
        return {int(x) for x in eos_ids}
    ids = set()
    eos = static_weights.eos_token_id
    if isinstance(eos, (list, tuple, np.ndarray)):
        ids.update(int(x) for x in eos)
    elif eos is not None:
        try:
            ids.add(int(eos))
        except Exception:
            pass
    env = os.environ.get("EOS_IDS") or os.environ.get("EOS_ID")
    if env and not ids:
        ids.update(int(x) for x in env.replace(",", " ").split())
    if not ids and fallback_luciole and static_weights.n_vocab > 261:
        # Luciole's <|im_end|>; only a fallback when metadata lacks eos
        if "luciole" in str(static_weights.metadata.get("model_name", "")).lower() \
           or "luciole" in str(static_weights.metadata.get("gguf_path", "")).lower():
            ids.add(capture_log.IM_END)
    return ids


@dataclass
class DecodeConfig:
    max_new_tokens: int = 256
    max_ctx: Optional[int] = None
    eos_ids: Optional[Sequence[int]] = None
    check_cache: bool = True
    trace_path: Optional[str] = None
    capture_timeout: float = 5.0
    capture_poll: float = 0.05
    completion_kwargs: Dict[str, Any] = field(default_factory=dict)
    fallback_luciole_eos: bool = True


def decode_prompt_rewrite(server, static_weights: StaticWeights, ladder,
                          prompt_ids: Sequence[int],
                          max_new_tokens: int = 256,
                          eos_ids=None,
                          max_ctx: Optional[int] = None,
                          check_cache: bool = True,
                          trace_path: Optional[str] = None,
                          capture_timeout: float = 5.0,
                          capture_poll: float = 0.05,
                          completion_kwargs: Optional[Dict[str, Any]] = None,
                          device=None,
                          cfg: Optional[DecodeConfig] = None,
                          reset_capture: bool = True) -> Dict[str, Any]:
    if cfg is not None:
        max_new_tokens = cfg.max_new_tokens
        max_ctx = cfg.max_ctx
        eos_ids = cfg.eos_ids
        check_cache = cfg.check_cache
        trace_path = cfg.trace_path
        capture_timeout = cfg.capture_timeout
        capture_poll = cfg.capture_poll
        completion_kwargs = cfg.completion_kwargs
    completion_kwargs = dict(completion_kwargs or {})
    eos_set = resolve_eos_ids(static_weights, eos_ids,
                              fallback_luciole=True if cfg is None else
                              cfg.fallback_luciole_eos)
    # allow explicit caller eos_ids to override metadata cleanly
    if eos_ids is not None:
        eos_set = resolve_eos_ids(static_weights, eos_ids, False)
    trace_fp = None
    if trace_path:
        os.makedirs(os.path.dirname(os.path.abspath(trace_path)), exist_ok=True)
        trace_fp = open(trace_path, "w")

    def log_warn(msg):
        if hasattr(server, "log_tail"):
            print("WARNING: " + msg, flush=True)
        else:
            print("WARNING: " + msg, flush=True)

    wall_start = time.perf_counter()
    runner = LadderRunner(ladder, static_weights, device=device)
    prompt_ids = [int(t) for t in prompt_ids]
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens <= 0:
        if trace_fp:
            trace_fp.close()
        return {"prompt_ids": prompt_ids, "tokens": [], "gen_tokens": [],
                "full_ids": prompt_ids, "text": "", "telemetry": [],
                "mismatch_count": 0, "mismatch_rate": 0.0, "n_steps": 0,
                "stop_reason": "max_new_tokens", "wall_ms": 0.0}
    if reset_capture and hasattr(server, "reset_capture"):
        server.reset_capture()

    ctx = list(prompt_ids)
    gen_tokens: List[int] = []
    telemetry: List[Dict[str, Any]] = []
    mismatch_count = 0
    compared = 0
    stop_reason = "max_new_tokens"

    # initial prefill request + capture of all prompt rows
    t_io = time.perf_counter()
    resp, batch, http_ms, capture_ms, cap_bytes = _request_and_capture(
        server, ctx, len(ctx), capture_timeout, capture_poll,
        completion_kwargs)
    io_ms = (time.perf_counter() - t_io) * 1000.0
    tokens, lmid, llast, _new_off = _unpack_batch(batch)
    capture_log.assert_alignment(ctx, tokens.tolist(), "initial prompt")
    if len(llast) != len(ctx) or len(lmid) != len(ctx):
        raise capture_log.CaptureAlignmentError(
            "initial capture row count mismatch: %d prompt tokens, lmid=%s llast=%s"
            % (len(ctx), lmid.shape, llast.shape))
    t_ladder = time.perf_counter()
    runner.prefill(ctx, lmid, llast)
    prefill_ladder_ms = (time.perf_counter() - t_ladder) * 1000.0
    hist_tokens = list(ctx)
    hist_lmid = lmid.copy()
    hist_llast = llast.copy()
    sampled = _response_token(resp)
    cur_timings = resp.get("timings", {}) if isinstance(resp, dict) else {}
    cur_http_ms = http_ms
    cur_capture_ms = capture_ms
    cur_capture_bytes = cap_bytes
    cur_ladder_ms = prefill_ladder_ms

    for step in range(max_new_tokens):
        step_t0 = time.perf_counter()
        t_head = time.perf_counter()
        accepted, margin = runner.next_token()
        head_ms = (time.perf_counter() - t_head) * 1000.0
        mismatch = (sampled is not None and int(accepted) != int(sampled))
        if sampled is not None:
            compared += 1
            if mismatch:
                mismatch_count += 1
        prompt_n, cache_n = _timing_fields(cur_timings)
        rec = {
            "step": step,
            "position": len(ctx) - 1,
            "sampled_token": None if sampled is None else int(sampled),
            "accepted_token": int(accepted),
            "mismatch": bool(mismatch),
            "margin": float(margin),
            "server_prompt_n": prompt_n,
            "server_cache_n": cache_n,
            "http_ms": float(cur_http_ms),
            "capture_ms": float(cur_capture_ms),
            "capture_bytes": int(cur_capture_bytes),
            "ladder_ms": float(cur_ladder_ms),
            "head_ms": float(head_ms),
        }
        ctx.append(int(accepted))
        gen_tokens.append(int(accepted))
        # stop before decoding the accepted token when it is EOS
        if int(accepted) in eos_set:
            stop_reason = "eos"
            rec["elapsed_ms"] = (time.perf_counter() - step_t0) * 1000.0
            telemetry.append(rec)
            if trace_fp:
                trace_fp.write(json.dumps(rec) + "\n")
                trace_fp.flush()
            break
        if step + 1 >= max_new_tokens:
            stop_reason = "max_new_tokens"
            rec["elapsed_ms"] = (time.perf_counter() - step_t0) * 1000.0
            telemetry.append(rec)
            if trace_fp:
                trace_fp.write(json.dumps(rec) + "\n")
                trace_fp.flush()
            break
        limit = max_ctx
        if limit is None:
            limit = getattr(server, "ctx", None)
        if limit is not None and len(ctx) >= int(limit):
            stop_reason = "context_limit"
            rec["elapsed_ms"] = (time.perf_counter() - step_t0) * 1000.0
            telemetry.append(rec)
            if trace_fp:
                trace_fp.write(json.dumps(rec) + "\n")
                trace_fp.flush()
            break

        prev_len = len(ctx) - 1
        t_io = time.perf_counter()
        resp, batch, http_ms, capture_ms, cap_bytes = _request_and_capture(
            server, ctx, 1, capture_timeout, capture_poll, completion_kwargs)
        io_ms = (time.perf_counter() - t_io) * 1000.0
        new_tokens, new_lmid, new_llast, _new_off = _unpack_batch(batch)
        timings = resp.get("timings", {}) if isinstance(resp, dict) else {}
        p_n, c_n = _timing_fields(timings)
        cache_ok = True
        if check_cache:
            if p_n is not None and int(p_n) != 1:
                cache_ok = False
            if c_n is not None and int(c_n) != prev_len:
                cache_ok = False
        new_list = [int(x) for x in new_tokens.tolist()]

        t_ladder = time.perf_counter()
        if cache_ok and new_list == [int(accepted)] and len(new_tokens) == 1:
            runner.append(int(accepted), new_lmid[0], new_llast[0])
            hist_tokens.append(int(accepted))
            hist_lmid = np.concatenate([hist_lmid, new_lmid[0:1]], axis=0)
            hist_llast = np.concatenate([hist_llast, new_llast[0:1]], axis=0)
        else:
            # cache miss/re-prefill or unexpected capture: reconcile, never
            # silently desynchronise ladder positions from KV positions.
            msg = ("prefix/capture mismatch at step %d: cache_ok=%s "
                   "prompt_n=%s cache_n=%s (expected 1/%d), captured_tokens=%s "
                   "expected_new=[%d]" %
                   (step, cache_ok, p_n, c_n, prev_len, new_list[:16],
                    int(accepted)))
            log_warn(msg)
            start = capture_log.suffix_match(new_list, ctx)
            if start is None:
                raise capture_log.CaptureAlignmentError(
                    msg + "; captured tokens are not a suffix of the prompt")
            ncap = len(new_list)
            if len(hist_tokens) < start:
                raise capture_log.CaptureAlignmentError(
                    msg + "; cannot rebuild prefix rows, history=%d start=%d" %
                    (len(hist_tokens), start))
            if len(hist_lmid) < start:
                raise capture_log.CaptureAlignmentError(
                    msg + "; missing historical rows up to %d" % start)
            # extend/overwrite history to cover the decoded suffix
            new_lmid_f = np.asarray(new_lmid, dtype=np.float32)
            new_llast_f = np.asarray(new_llast, dtype=np.float32)
            need = start + ncap
            if len(hist_tokens) < need:
                hist_tokens.extend([int(t) for t in new_list[
                    len(hist_tokens) - start:]])
            if len(hist_lmid) < need:
                pad = need - len(hist_lmid)
                hist_lmid = np.concatenate(
                    [hist_lmid, np.zeros((pad, hist_lmid.shape[1]),
                                         dtype=np.float32)], axis=0)
                hist_llast = np.concatenate(
                    [hist_llast, np.zeros((pad, hist_llast.shape[1]),
                                          dtype=np.float32)], axis=0)
            hist_lmid[start:need] = new_lmid_f[:ncap]
            hist_llast[start:need] = new_llast_f[:ncap]
            # rebuild ladder over all accepted tokens up to the last decoded row
            hist_tokens = hist_tokens[:need]
            if [int(t) for t in hist_tokens] != ctx[:need]:
                raise capture_log.CaptureAlignmentError(
                    msg + "; rebuilt history tokens do not match ctx")
            runner.reset()
            if need > prev_len + 1:
                raise capture_log.CaptureAlignmentError(
                    msg + "; captured %d rows for prompt suffix but ctx has %d" %
                    (need, len(ctx)))
            # after this request the decoded sequence prefix is ctx (need == len(ctx))
            runner.prefill(hist_tokens, hist_lmid[:need], hist_llast[:need])
            if need < len(ctx):
                # capture only covered a suffix shorter than ctx; caller history
                # cannot fill the gap safely
                raise capture_log.CaptureAlignmentError(
                    msg + "; capture suffix length %d < prompt length %d" %
                    (need, len(ctx)))
            # if captured only [accepted], we already appended above; runner
            # state is now aligned over ctx
        cur_ladder_ms = (time.perf_counter() - t_ladder) * 1000.0
        sampled = _response_token(resp)
        cur_timings = timings
        cur_http_ms = http_ms
        cur_capture_ms = capture_ms
        cur_capture_bytes = cap_bytes
        rec["elapsed_ms"] = (time.perf_counter() - step_t0) * 1000.0
        rec["request_io_ms"] = float(io_ms)
        telemetry.append(rec)
        if trace_fp:
            trace_fp.write(json.dumps(rec) + "\n")
            trace_fp.flush()
    else:
        stop_reason = "max_new_tokens"

    if trace_fp:
        trace_fp.close()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    text = ""
    if hasattr(server, "detokenize"):
        try:
            text = server.detokenize(gen_tokens)
        except Exception:
            text = ""
    rate = (mismatch_count / compared) if compared else 0.0
    return {
        "prompt_ids": prompt_ids,
        "tokens": gen_tokens,
        "gen_tokens": gen_tokens,
        "full_ids": ctx,
        "text": text,
        "telemetry": telemetry,
        "mismatch_count": int(mismatch_count),
        "mismatch_rate": float(rate),
        "n_steps": len(gen_tokens),
        "n_compared": compared,
        "stop_reason": stop_reason,
        "wall_ms": wall_ms,
        "prefill_ladder_ms": prefill_ladder_ms,
    }


def generate(server, static_weights, ladder, prompt_ids, **kwargs):
    return decode_prompt_rewrite(server, static_weights, ladder, prompt_ids,
                                 **kwargs)


def _parse_prompt_ids(text):
    return [int(x) for x in text.replace(",", " ").split()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Option 2 black-box ladder decoder")
    ap.add_argument("--model", default=os.environ.get("B0_MODEL", None),
                    help="GGUF backbone (or use --static)")
    ap.add_argument("--static", default=None,
                    help="static weights .npz (token_embd + output)")
    ap.add_argument("--ladder", required=True, help="ladder checkpoint")
    ap.add_argument("--prompt", default=None, help="raw prompt text")
    ap.add_argument("--prompt-ids", default=None,
                    help="comma/space separated prompt token ids")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--server-bin", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--eos-ids", default=None)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-cache-check", action="store_true")
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--no-detokenize", action="store_true")
    args = ap.parse_args(argv)

    static = load_static_weights(args.static, args.model)
    ladder = load_ladder(args.ladder, device=args.device)
    eos = None
    if args.eos_ids:
        eos = [int(x) for x in args.eos_ids.replace(",", " ").split()]
    if args.prompt_ids:
        prompt_ids = _parse_prompt_ids(args.prompt_ids)
    else:
        prompt_text = args.prompt or "Hello"
        prompt_ids = None
    from .server import InlineServer
    srv = InlineServer(model=args.model or static.metadata.get("gguf_path"),
                       server_bin=args.server_bin, port=args.port,
                       ctx=args.ctx, ngl=args.ngl, run_dir=args.run_dir)
    started_here = False
    try:
        if not args.no_start:
            srv.start()
            started_here = True
        if prompt_ids is None:
            prompt_ids = srv.tokenize(prompt_text, parse_special=True)
        res = decode_prompt_rewrite(
            srv, static, ladder, prompt_ids,
            max_new_tokens=args.max_new, eos_ids=eos,
            check_cache=not args.no_cache_check, trace_path=args.trace,
            max_ctx=args.ctx, device=args.device)
        if args.no_detokenize:
            res.pop("text", None)
        print(json.dumps({k: v for k, v in res.items() if k != "telemetry"},
                         indent=2, ensure_ascii=False))
        print("telemetry steps:", len(res["telemetry"]),
              "mismatch_rate:", res["mismatch_rate"], file=os.sys.stderr)
    finally:
        if started_here:
            srv.stop()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
