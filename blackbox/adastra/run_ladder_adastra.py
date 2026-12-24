#!/usr/bin/env python3
"""Option-2 blackbox ladder XP (same protocol as the lully CPU run) on Adastra.

Stages (each is one CLI subcommand so they can share one Slurm allocation):
  static   : dequantize token_embd / output from the GGUF -> npz
  capture  : inline-capture D, static-head vanilla accuracy
  server   : vanilla greedy accuracy from the actual server (all prefixes)
  train    : train the 2-layer transformer ladder on D (train == test)
  decode   : end-to-end Option 2 prompt-rewrite decode + timing breakdown
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HOME = os.environ.get("BB_BASE", "/lus/home/PERSO/grp_ccerisara/ccerisara")
REPO = os.path.join(HOME, "llama_new")
NAME = os.environ.get("BB_NAME", "qwen35-9b")
MODEL = os.environ.get("BB_MODEL", os.path.join(HOME, "ggufs", "Qwen3.5-9B-Q4_K_M.gguf"))
BIN = os.environ.get("BB_BIN", os.path.join(REPO, "build", "bin", "llama-server"))
GGUFPY = os.path.join(REPO, "gguf-py")
TESTDIR = os.environ.get("BB_TESTDIR", os.path.join(HOME, "ladder_9b_adastra"))
STATIC = os.path.join(TESTDIR, "%s.static.npz" % NAME)
ROLL = os.path.join(TESTDIR, "rollouts_%s.pkl" % NAME)
CKPT = os.path.join(TESTDIR, "ladder_%s.pt" % NAME)

D = [
    "France's capital city is Paris.",
    "Gold's chemical symbol is Au.",
    "Dune was written by Frank Herbert.",
    "Hexadecimal 255 is written FF.",
    "The square root of 144 equals 12.",
    "Smallest prime greater than 100 is 101.",
]


def _threads(args):
    import torch
    torch.set_num_threads(int(args.threads))


def load_static(device="cpu"):
    from blackbox.static_weights import load_static_weights
    if GGUFPY not in sys.path:
        sys.path.insert(0, GGUFPY)
    return load_static_weights(STATIC, MODEL)


def mk_server(args, env_extra=None):
    from blackbox.server import InlineServer
    env = {"LOGITS_ALL": "1"}
    env.update(env_extra or {})
    return InlineServer(model=MODEL, server_bin=BIN, ngl=args.ngl, ctx=args.ctx,
                        n_threads=args.threads, env=env,
                        health_timeout=float(os.environ.get("BB_HEALTH_TIMEOUT", "900")),
                        request_timeout=float(os.environ.get("BB_REQ_TIMEOUT", "900")),
                        cleanup=False)


def stage_static(args):
    from blackbox.static_weights import extract_static_weights
    if GGUFPY not in sys.path:
        sys.path.insert(0, GGUFPY)
    if os.path.exists(STATIC):
        print("static exists", STATIC, os.path.getsize(STATIC))
        return 0
    t = time.time()
    meta = extract_static_weights(MODEL, STATIC, dtype="float16")
    print("extracted in %.1f s" % (time.time() - t))
    keys = ("n_vocab", "n_embd", "tied", "architecture", "bos_token_id",
            "eos_token_id", "token_embd_type", "output_type", "n_tensors")
    print(json.dumps({k: meta[k] for k in keys if k in meta}, indent=2))
    print("size", os.path.getsize(STATIC))
    return 0


def stage_capture(args, srv=None):
    from blackbox.server import InlineServer
    static = load_static()
    print("static", static.token_embd.shape, static.output.shape, static.token_embd.dtype)
    own = srv is None
    if own:
        srv = mk_server(args)
        t0 = time.time()
        srv.start()
        print("server up in %.2f s at %s" % (time.time() - t0, srv.run_dir))
    rollouts, http, cap, prefill_ms, decode_ms = [], [], [], [], []
    match_final = 0
    try:
        for si, text in enumerate(D):
            full = srv.tokenize(text, parse_special=True)
            toks, targets = full[:-1], full[1:]
            r = srv.complete_and_capture(toks, n_predict=1, cache_prompt=False,
                                         min_rows=len(toks), capture_timeout=60.0,
                                         timeout=300)
            b = r["capture"]
            assert b is not None and b.tokens.tolist() == list(toks), (b.tokens.shape, toks)
            assert b.lmid.shape == (len(toks), static.n_embd), b.lmid.shape
            assert b.llast.shape == (len(toks), static.n_embd), b.llast.shape
            pred, _ = static.argmax_with_margin(b.llast[-1].astype(np.float32))
            sampled = int(r["tokens"][-1])
            match_final += int(int(pred) == sampled)
            tm = r["response"].get("timings", {})
            prefill_ms.append(float(tm.get("predicted_ms", 0.0)))
            decode_ms.append(float(tm.get("predicted_ms", 0.0)))
            rollouts.append({"tokens": np.asarray(toks, np.int64),
                             "targets": np.asarray(targets, np.int64),
                             "lrows": b.lmid.astype(np.float32),
                             "nrows": b.llast.astype(np.float32),
                             "loss_mask": np.ones(len(toks), bool),
                             "n_prompt": len(toks)})
            http.append(r["http_ms"])
            cap.append(r["capture_ms"])
            print("[%d] T=%2d srv=%6d py=%6d match=%d http=%7.1fms cap=%5.2fms :: %s"
                  % (si, len(toks), sampled, int(pred), int(pred) == sampled,
                     r["http_ms"], r["capture_ms"], text))
    finally:
        if own:
            srv.stop()
    correct = total = 0
    ll, margins = [], []
    for r in rollouts:
        logits = static.logits(r["nrows"])
        pred = np.argmax(logits, axis=-1)
        t = r["targets"]
        correct += int(np.sum(pred == t))
        total += len(t)
        m = np.max(logits, -1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), -1))
        ll.extend((logits[np.arange(len(t)), t] - lse).tolist())
        part = np.partition(logits, -2, -1)[:, -2:]
        margins.extend((part[:, -1] - part[:, -2]).tolist())
    vanilla = {"all_pos_accuracy": correct / total, "correct": correct, "total": total,
               "negative_loglikelihood": float(-np.mean(ll)),
               "margin_mean": float(np.mean(margins)),
               "static_final_match_server": match_final, "n_prompts": len(D),
               "mean_http_ms": float(np.mean(http)),
               "mean_capture_ms": float(np.mean(cap)),
               "capture_rows": int(sum(len(r["tokens"]) for r in rollouts)),
               "capture_file_bytes": os.path.getsize(srv.activs_path),
               "server_startup_s": srv.start_elapsed,
               "ngl": args.ngl, "ctx": args.ctx, "threads": args.threads}
    pickle.dump(rollouts, open(ROLL, "wb"))
    json.dump(vanilla, open(os.path.join(TESTDIR, "vanilla_static.json"), "w"), indent=2)
    print("VANILLA", json.dumps(vanilla, indent=2))
    return 0


def stage_server(args, srv=None):
    rollouts = pickle.load(open(ROLL, "rb"))
    static = load_static()
    own = srv is None
    if own:
        srv = mk_server(args)
        t0 = time.time()
        srv.start()
        print("server up in %.2f s" % (time.time() - t0))
    correct = total = agree = 0
    http, mism = [], []
    try:
        for ri, r in enumerate(rollouts):
            toks = r["tokens"].tolist()
            targets = r["targets"].tolist()
            for i in range(len(toks)):
                t0 = time.perf_counter()
                resp = srv.completion(toks[:i + 1], n_predict=1, cache_prompt=True)
                http.append((time.perf_counter() - t0) * 1000.0)
                tok = int(resp["tokens"][-1]) if resp.get("tokens") else -1
                tgt = int(targets[i])
                correct += int(tok == tgt)
                total += 1
                sp, _ = static.argmax_with_margin(r["nrows"][i].astype(np.float32))
                agree += int(int(sp) == tok)
                mism.append((ri, i, int(sp), tok, tgt))
    finally:
        if own:
            srv.stop()
    out = {"all_pos_accuracy": correct / total, "correct": correct, "total": total,
           "static_server_agreement": agree / total,
           "mean_http_ms": float(np.mean(http)),
           "median_http_ms": float(np.median(http)),
           "min_http_ms": float(np.min(http)),
           "max_http_ms": float(np.max(http)),
           "mismatches": [m for m in mism if m[2] != m[3]]}
    json.dump(out, open(os.path.join(TESTDIR, "vanilla_server.json"), "w"), indent=2)
    print("SERVER VANILLA", json.dumps({k: v for k, v in out.items() if k != "mismatches"}, indent=2))
    return 0


def stage_plain(args, srv=None):
    """Plain backbone loop (no ladder) with prefix cache: the Option-2 baseline."""
    from blackbox.bench import benchmark_plain
    rollouts = pickle.load(open(ROLL, "rb"))
    own = srv is None
    if own:
        srv = mk_server(args)
        t0 = time.time()
        srv.start()
        print("server up in %.2f s" % (time.time() - t0))
    allhttp, n, wall = [], 0, 0.0
    try:
        for r in rollouts:
            toks = r["tokens"].tolist()
            p = benchmark_plain(srv, toks[:1], max_new_tokens=len(toks), eos_ids=[])
            allhttp.extend([t["http_ms"] for t in p["telemetry"]])
            n += p["n_steps"]
            wall += p["wall_ms"]
    finally:
        if own:
            srv.stop()
    out = {"tokens": n, "wall_ms": wall, "ms_per_token": wall / max(1, n),
           "http_mean_ms": float(np.mean(allhttp)),
           "http_median_ms": float(np.median(allhttp)),
           "http_min_ms": float(np.min(allhttp)),
           "http_max_ms": float(np.max(allhttp))}
    json.dump(out, open(os.path.join(TESTDIR, "plain_baseline.json"), "w"), indent=2)
    print("PLAIN BASELINE", json.dumps(out, indent=2))
    return 0


def stage_train(args):
    _threads(args)
    from blackbox.ladder_model import LadderConfig, make_ladder
    from blackbox.train import train_ladder, evaluate_ladder
    rollouts = pickle.load(open(ROLL, "rb"))
    static = load_static()
    cfg = LadderConfig(n_embd=static.n_embd, n_embd_in=static.n_embd,
                       act_dim=static.n_embd, mid_dim=static.n_embd,
                       last_dim=static.n_embd)
    ladder = make_ladder(cfg, backend="torch", seed=0)
    dev = args.device
    if dev and dev != "cpu":
        import torch
        ladder = ladder.to(torch.device(dev))
    print("params", sum(p.numel() for p in ladder.parameters()), "device", dev)
    t = time.time()
    stats = train_ladder(rollouts, static, ladder=ladder, epochs=args.epochs,
                         batch_size=len(rollouts), lr=args.lr, device=dev, seed=0,
                         verbose=True, save_path=CKPT, chunk_tokens=16)
    train_wall = time.time() - t
    model = stats.pop("ladder")
    ev = evaluate_ladder(model, rollouts, static, device=dev, chunk_tokens=16)
    out = {"epochs": args.epochs, "lr": args.lr, "device": dev,
           "steps": stats["steps"], "final_loss": stats["loss"],
           "train_wall_s": train_wall,
           "train_per_step_s": train_wall / max(1, stats["steps"]), "eval": ev}
    json.dump(out, open(os.path.join(TESTDIR, "train_eval%s.json" % args.tag), "w"), indent=2)
    print("TRAIN/EVAL", json.dumps(out, indent=2))
    return 0


def stage_decode(args, srv=None):
    _threads(args)
    from blackbox.ladder_model import load_ladder
    from blackbox.generate import decode_prompt_rewrite
    rollouts = pickle.load(open(ROLL, "rb"))
    static = load_static()
    ladder = load_ladder(CKPT, device=args.device)
    own = srv is None
    if own:
        srv = mk_server(args)
        t0 = time.time()
        srv.start()
        print("server up in %.2f s" % (time.time() - t0))
    steps = match = mism = 0
    wall = 0.0
    tel = []
    try:
        for ri, r in enumerate(rollouts):
            prompt = [int(r["tokens"][0])]
            targets = [int(x) for x in r["targets"]]
            res = decode_prompt_rewrite(srv, static, ladder, prompt,
                                        max_new_tokens=len(targets), eos_ids=[],
                                        max_ctx=args.ctx, check_cache=True,
                                        trace_path=os.path.join(TESTDIR, "trace%s_%d.jsonl" % (args.tag, ri)),
                                        device=args.device, reset_capture=True,
                                        capture_timeout=60.0)
            gen = res["gen_tokens"]
            ok = sum(int(a) == int(b) for a, b in zip(gen, targets))
            steps += len(targets)
            match += ok
            mism += int(res.get("mismatch_count", 0))
            wall += res.get("wall_ms", 0.0)
            tel.extend(res.get("telemetry", []))
            print("[%d] T=%2d match=%d/%d mismatch=%d wall=%.0fms stop=%s"
                  % (ri, len(targets), ok, len(targets), res.get("mismatch_count", 0),
                     res.get("wall_ms", 0.0), res.get("stop_reason")))
        summ = {}
        for fld in ["elapsed_ms", "http_ms", "capture_ms", "ladder_ms", "head_ms", "margin"]:
            v = [t[fld] for t in tel if t.get(fld) is not None]
            if v:
                summ[fld] = {"mean": float(np.mean(v)), "median": float(np.median(v)),
                             "p95": float(np.percentile(v, 95)), "max": float(np.max(v))}
        out = {"accuracy": match / steps, "correct": match, "total": steps,
               "ladder_vs_vanilla_mismatches": mism,
               "compared": sum(1 for t in tel if t.get("sampled_token") is not None),
               "wall_ms_total": wall, "ms_per_token": wall / max(1, steps),
               "device": args.device,
               "server_prompt_n_values": sorted({t.get("server_prompt_n") for t in tel}),
               "timing": summ,
               "capture_bytes_total": int(sum(int(t.get("capture_bytes", 0)) for t in tel))}
        json.dump(out, open(os.path.join(TESTDIR, "option2%s.json" % args.tag), "w"), indent=2)
        print("OPTION2", json.dumps(out, indent=2))
    finally:
        if own:
            srv.stop()
    return 0


def stage_xp(args):
    """One server for every stage: the model load of a 50 GB GGUF dominates.

    Order: capture -> server-vs-static -> plain baseline -> (server idle) train
    -> decode. Training needs no server, so the same instance is reused for the
    decode stage instead of paying another multi-minute model load.
    """
    from blackbox.server import InlineServer
    srv = mk_server(args)
    t0 = time.time()
    srv.start()
    print("server up in %.2f s at %s" % (time.time() - t0, srv.run_dir))
    rc = 0
    try:
        for fn in (stage_capture, stage_server, stage_plain):
            try:
                rc |= fn(args, srv=srv)
            except Exception as exc:
                rc |= 1
                print("STAGE %s failed: %r" % (fn.__name__, exc), flush=True)
        rc |= stage_train(args)
        rc |= stage_decode(args, srv=srv)
        if args.device != "cpu":
            import copy
            a2 = copy.copy(args)
            a2.device = "cpu"
            a2.tag = args.tag + "_cpu"
            try:
                rc |= stage_decode(a2, srv=srv)
            except Exception as exc:
                print("STAGE decode_cpu failed: %r" % exc, flush=True)
    finally:
        srv.stop()
    return rc


def main():
    global CKPT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["static", "capture", "server", "plain", "train", "decode", "xp"])
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    CKPT = a.ckpt
    os.makedirs(TESTDIR, exist_ok=True)
    if a.stage == "static":
        return stage_static(a)
    if a.stage == "capture":
        return stage_capture(a)
    if a.stage == "server":
        return stage_server(a)
    if a.stage == "plain":
        return stage_plain(a)
    if a.stage == "train":
        return stage_train(a)
    if a.stage == "xp":
        return stage_xp(a)
    return stage_decode(a)


if __name__ == "__main__":
    sys.exit(main())
