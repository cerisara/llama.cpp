"""Wall-time / memory breakdown benchmark for the Option 2 decoder."""
from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import capture_log
from .generate import decode_prompt_rewrite
from .ladder_model import load_ladder
from .static_weights import load_static_weights


def _stats(vals):
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)],
                   dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "median": None, "p95": None, "sum": 0.0}
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "sum": float(np.sum(a)),
    }


def summarize_telemetry(res: Dict[str, Any]) -> Dict[str, Any]:
    tel = res.get("telemetry", [])
    fields = ["elapsed_ms", "http_ms", "capture_ms", "ladder_ms", "head_ms",
              "request_io_ms", "margin"]
    summary = {}
    for f in fields:
        summary[f] = _stats([s.get(f) for s in tel])
    summary["capture_bytes_total"] = int(sum(int(s.get("capture_bytes", 0))
                                             for s in tel))
    summary["n_steps"] = len(tel)
    summary["n_compared"] = int(res.get("n_compared", 0))
    summary["mismatch_count"] = int(res.get("mismatch_count", 0))
    summary["mismatch_rate"] = float(res.get("mismatch_rate", 0.0))
    summary["wall_ms"] = float(res.get("wall_ms", 0.0))
    n = max(1, len(tel))
    summary["ms_per_token"] = summary["wall_ms"] / n
    summary["tokens_per_s"] = (1000.0 * len(tel) / summary["wall_ms"]
                               if summary["wall_ms"] > 0 else 0.0)
    # other = wall per step minus the measured components
    other = []
    for s in tel:
        comp = sum(float(s.get(k) or 0.0) for k in
                   ("http_ms", "capture_ms", "ladder_ms", "head_ms"))
        other.append(max(0.0, float(s.get("elapsed_ms", 0.0)) - comp))
    summary["other_ms"] = _stats(other)
    return summary


def memory_snapshot(activs_path: Optional[str] = None,
                    torch_module=None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        out["rss_bytes"] = int(ru.ru_maxrss * 1024)
    except Exception:
        pass
    if activs_path and os.path.exists(activs_path):
        out["capture_file_bytes"] = int(os.path.getsize(activs_path))
    if torch_module is not None and getattr(torch_module, "cuda", None) and \
       torch_module.cuda.is_available():
        try:
            out["cuda_allocated_bytes"] = int(torch_module.cuda.memory_allocated())
            out["cuda_peak_bytes"] = int(torch_module.cuda.max_memory_allocated())
        except Exception:
            pass
    return out


def benchmark_decode(server, static_weights, ladder, prompt_ids,
                     max_new_tokens: int = 64,
                     eos_ids=None,
                     trace_path: Optional[str] = None,
                     device=None,
                     plain_baseline: bool = False,
                     **decode_kwargs) -> Dict[str, Any]:
    tracemalloc.start()
    try:
        res = decode_prompt_rewrite(
            server, static_weights, ladder, prompt_ids,
            max_new_tokens=max_new_tokens, eos_ids=eos_ids,
            trace_path=trace_path, device=device, **decode_kwargs)
        cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    summary = summarize_telemetry(res)
    activs = getattr(server, "activs_path", None)
    try:
        import torch
    except Exception:
        torch = None
    mem = memory_snapshot(activs, torch)
    mem["python_traced_current_bytes"] = int(cur)
    mem["python_traced_peak_bytes"] = int(peak)
    out = {
        "summary": summary,
        "memory": mem,
        "tokens": res.get("tokens", []),
        "stop_reason": res.get("stop_reason"),
        "text": res.get("text", ""),
        "telemetry": res.get("telemetry", []),
    }
    if plain_baseline:
        out["plain"] = benchmark_plain(server, prompt_ids,
                                       max_new_tokens=max_new_tokens,
                                       eos_ids=eos_ids)
    return out


def benchmark_plain(server, prompt_ids, max_new_tokens: int = 64,
                    eos_ids=None) -> Dict[str, Any]:
    """Baseline one-token-at-a-time plain server loop (no ladder head)."""
    if hasattr(server, "reset_capture"):
        server.reset_capture()
    ctx = [int(t) for t in prompt_ids]
    times = []
    tokens = []
    eos = set(int(x) for x in (eos_ids or []))
    t_all = time.perf_counter()
    for step in range(max_new_tokens):
        t0 = time.perf_counter()
        resp = server.completion(ctx, n_predict=1, cache_prompt=True)
        dt = (time.perf_counter() - t0) * 1000.0
        toks = resp.get("tokens") or []
        if not toks:
            break
        tok = int(toks[-1])
        tokens.append(tok)
        ctx.append(tok)
        times.append({"step": step, "http_ms": dt, "token": tok,
                      "timings": resp.get("timings", {})})
        if tok in eos:
            break
    wall_ms = (time.perf_counter() - t_all) * 1000.0
    ms = [x["http_ms"] for x in times]
    return {
        "n_steps": len(times),
        "tokens": tokens,
        "wall_ms": wall_ms,
        "http_ms": _stats(ms),
        "ms_per_token": wall_ms / max(1, len(times)),
        "tokens_per_s": (1000.0 * len(times) / wall_ms) if wall_ms else 0.0,
        "telemetry": times,
    }


def print_report(res: Dict[str, Any]):
    s = res["summary"]
    print("Option 2 benchmark: %d tokens, %.1f ms wall, "
          "%.2f ms/token (%.1f tok/s), mismatch=%.3f" %
          (s["n_steps"], s["wall_ms"], s["ms_per_token"],
           s["tokens_per_s"], s["mismatch_rate"]))
    for k in ("http_ms", "capture_ms", "ladder_ms", "head_ms", "other_ms"):
        v = s[k]
        print("  %-11s mean=%8.3f  median=%8.3f  p95=%8.3f ms" %
              (k, v["mean"] or 0.0, v["median"] or 0.0, v["p95"] or 0.0))
    print("  capture bytes:", s["capture_bytes_total"],
          "memory:", res.get("memory", {}))
    if "plain" in res:
        p = res["plain"]
        print("  plain baseline: %.1f ms wall, %.2f ms/token (%.1f tok/s)" %
              (p["wall_ms"], p["ms_per_token"], p["tokens_per_s"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark Option 2 black-box decoder")
    ap.add_argument("--model", default=os.environ.get("B0_MODEL"))
    ap.add_argument("--static", default=None)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--prompt-ids", default=None)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--server-bin", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--eos-ids", default=None)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--plain", action="store_true")
    args = ap.parse_args(argv)
    static = load_static_weights(args.static, args.model)
    ladder = load_ladder(args.ladder, device=args.device)
    from .server import InlineServer
    srv = InlineServer(model=args.model or static.metadata.get("gguf_path"),
                       server_bin=args.server_bin, port=args.port,
                       ctx=args.ctx, ngl=args.ngl, run_dir=args.run_dir)
    eos = ([int(x) for x in args.eos_ids.replace(",", " ").split()]
           if args.eos_ids else None)
    try:
        srv.start()
        if args.prompt_ids:
            prompt_ids = [int(x) for x in
                          args.prompt_ids.replace(",", " ").split()]
        else:
            prompt_ids = srv.tokenize(args.prompt, parse_special=True)
        res = benchmark_decode(
            srv, static, ladder, prompt_ids,
            max_new_tokens=args.max_new, eos_ids=eos,
            trace_path=args.trace, device=args.device,
            plain_baseline=args.plain)
        print_report(res)
        print(json.dumps({k: v for k, v in res.items()
                          if k != "telemetry"}, indent=2, default=str))
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
