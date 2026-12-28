#!/usr/bin/env python3
"""Option-2 ladder RL on the procedural BFCL-like environments (Adastra).

Stages:
  capture : launch capture_inline llama-server, render + tokenize one episode
            per environment, capture full-sequence l_out-K/result_norm rows,
            save rollouts pickle + episode metadata.
  train   : load captured rollouts, run multi-environment policy-gradient RL
            (all environments in every batch), evaluate held-out gold-token
            positions before/after, save ladder checkpoint + JSONL metrics.

The server is stopped before training starts so the 95B backbone's GPU memory
is freed; the RL stage needs only the frozen static head + ladder.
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
XP = os.environ.get("BB_XP", "/lus/home/CT10/cad18201/ccerisara/xp")
MODEL = os.environ.get(
    "BB_MODEL",
    "/lus/home/CT10/cad18201/ccerisara/ggufs/"
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
BIN = os.environ.get("BB_BIN",
                     os.path.join(REPO, "build", "bin", "llama-server"))
GGUFPY = os.path.join(REPO, "gguf-py")
TESTDIR = os.environ.get("BB_RL_TESTDIR",
                         os.path.join(XP, "data", "rl_envs"))
STATIC = os.environ.get("BB_STATIC",
                        os.path.join(XP, "data", "nemo95b.static.npz"))
ROLL = os.path.join(TESTDIR, "rl_envs_rollouts.pkl")
EPISODES_JSONL = os.path.join(TESTDIR, "rl_envs_episodes.jsonl")
CAPTURE_SUMMARY = os.path.join(TESTDIR, "rl_envs_capture.json")
CKPT = os.environ.get("BB_RL_CKPT",
                      os.path.join(TESTDIR, "ladder_rl_envs.pt"))
METRICS = os.path.join(TESTDIR, "rl_envs_metrics.jsonl")
TRAIN_SUMMARY = os.path.join(TESTDIR, "rl_envs_train.json")


def load_static(device="cpu"):
    from blackbox.static_weights import load_static_weights
    if GGUFPY not in sys.path:
        sys.path.insert(0, GGUFPY)
    return load_static_weights(STATIC, MODEL)


def mk_server(args):
    from blackbox.server import InlineServer
    env = {"LOGITS_ALL": "1"}
    run_dir = os.path.join(TESTDIR, "server_run")
    return InlineServer(
        model=MODEL, server_bin=BIN, ngl=args.ngl, ctx=args.ctx,
        n_threads=args.threads, env=env,
        run_dir=run_dir,
        log_path=os.path.join(TESTDIR, "server.log"),
        health_timeout=float(os.environ.get("BB_HEALTH_TIMEOUT", "2400")),
        request_timeout=float(os.environ.get("BB_REQ_TIMEOUT", "1800")),
        cleanup=False)


def stage_capture(args):
    from blackbox.environments import list_environments
    from blackbox.environments import write_jsonl
    from blackbox.rl_environments import capture_episodes, make_episodes_for_envs
    os.makedirs(TESTDIR, exist_ok=True)
    envs = None
    if args.envs:
        envs = [x.strip() for x in args.envs.split(",") if x.strip()]
    elif args.environment:
        envs = [args.environment]
    episodes = make_episodes_for_envs(seed=args.seed,
                                      envs=envs,
                                      noise_scale=args.noise_scale,
                                      fmt=args.format)
    write_jsonl(episodes, EPISODES_JSONL)
    print("[capture] %d episodes across envs=%s (noise_scale=%s fmt=%s)" %
          (len(episodes), [e.env_name for e in episodes],
           args.noise_scale, args.format), flush=True)
    # Capture only needs n_embd (for shape checks); loading the fp16 output
    # head as well wastes 1.6 GB of the tight 30 GB job memory budget.
    from blackbox.static_weights import StaticWeights
    with np.load(STATIC, allow_pickle=False) as z:
        te = z["token_embd"]
        meta = {}
        if "__meta__" in z:
            meta = json.loads(str(z["__meta__"].item()))
    static = StaticWeights(te, None, metadata=meta, tied=True)
    print("[capture] static token_embd=%s output=%s dtype=%s (token-only)" %
          (static.token_embd.shape, static.token_embd.shape,
           static.token_embd.dtype), flush=True)
    srv = mk_server(args)
    t0 = time.time()
    srv.start()
    startup = time.time() - t0
    print("[capture] server up in %.1fs at %s (log %s)" %
          (startup, srv.run_dir, srv.log_path), flush=True)
    spill_dir = os.path.join(TESTDIR, "rollouts_spill")
    try:
        captured = capture_episodes(
            srv, episodes, static, fmt=None, verbose=True,
            spill_dir=spill_dir,
            capture_timeout=args.capture_timeout,
            request_timeout=args.request_timeout)
    finally:
        srv.stop()
    # The activation capture log is only an intermediate buffer; remove it as
    # soon as the server is gone (it is ~24 KB per prompt token, several GB for
    # 20 long-context environments, and the project group quota is 30 GB).
    try:
        if os.path.exists(srv.activs_path):
            os.remove(srv.activs_path)
    except OSError:
        pass
    # Server is stopped: rebuild the full in-memory list from spilled files.
    rollouts = []
    for item in captured:
        if "__spill_path__" in item:
            with open(item["__spill_path__"], "rb") as f:
                r = pickle.load(f)
        else:
            r = item
        r["server_startup_s"] = startup
        rollouts.append(r)
    with open(ROLL, "wb") as f:
        pickle.dump(rollouts, f, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        import shutil
        shutil.rmtree(spill_dir)
    except OSError:
        pass
    summary = {
        "n_envs": len(rollouts),
        "envs": [r["env_name"] for r in rollouts],
        "server_startup_s": startup,
        "static": STATIC,
        "model": MODEL,
        "ctx": args.ctx,
        "seed": args.seed,
        "noise_scale": args.noise_scale,
        "episodes": [{
            "env_name": r["env_name"], "seed": r["seed"],
            "format": r["format"], "tokens": int(len(r["tokens"])),
            "assistant_tokens": int(len(r["state_positions"])),
            "capture_http_ms": r["capture_http_ms"],
            "capture_ms": r["capture_ms"],
            "capture_bytes": r["capture_bytes"],
        } for r in rollouts],
        "total_tokens": int(sum(len(r["tokens"]) for r in rollouts)),
        "rollouts_path": ROLL,
        "episodes_jsonl": EPISODES_JSONL,
    }
    with open(CAPTURE_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    print("[capture] summary:\n" + json.dumps(summary, indent=2), flush=True)
    return 0


def stage_train(args):
    import torch
    from blackbox.ladder_model import LadderConfig, load_ladder, make_ladder
    from blackbox.rl_environments import train_rl_environments
    torch.set_num_threads(int(args.threads))
    os.makedirs(TESTDIR, exist_ok=True)
    if not os.path.exists(ROLL):
        raise FileNotFoundError("missing captured rollouts: %s (run capture)" %
                                ROLL)
    with open(ROLL, "rb") as f:
        rollouts = pickle.load(f)
    static = load_static()
    ladder = None
    if args.init_ladder:
        ladder = load_ladder(args.init_ladder, device=args.device)
        print("[train] loaded init ladder", args.init_ladder, flush=True)
    elif args.random_head_std <= 0 and not args.fresh_zero:
        # keep default zero-init from make_ladder; flag kept for clarity
        pass
    cfg = LadderConfig(
        n_embd=static.n_embd, n_embd_in=static.n_embd,
        act_dim=static.n_embd, mid_dim=static.n_embd,
        last_dim=static.n_embd, d_model=args.d_model,
        n_heads=args.n_heads, d_ff=None)
    print("[train] rollouts=%d envs=%s device=%s d_model=%d steps=%d lr=%g" %
          (len(rollouts), sorted({r['env_name'] for r in rollouts}),
           args.device, cfg.d_model, args.steps, args.lr), flush=True)
    t0 = time.time()
    stats = train_rl_environments(
        rollouts, static, ladder=ladder, config=cfg,
        steps=args.steps, positions_per_env=args.positions_per_env,
        group_size=args.group_size, top_m=args.top_m,
        temperature=args.temperature, lr=args.lr,
        lam_bias=args.lam_bias, entropy_coef=args.entropy_coef,
        max_len=args.max_len, grad_clip=args.grad_clip,
        min_pg=args.min_pg, random_head_std=args.random_head_std,
        device=args.device, seed=args.seed,
        eval_every=args.eval_every, eval_max_entries=args.eval_max,
        save_path=args.ckpt or CKPT, metrics_path=METRICS,
        save_every=args.save_every, micro_batch=args.micro_batch,
        max_tokens_per_batch=args.max_tokens_per_batch,
        n_saves=args.n_saves,
        verbose=True)
    wall = time.time() - t0
    model = stats.pop("ladder")
    out = dict(stats)
    out["wall_s"] = wall
    out["checkpoint"] = os.path.abspath(args.ckpt or CKPT)
    out["metrics"] = os.path.abspath(METRICS)
    out["static"] = STATIC
    out["model"] = MODEL
    with open(TRAIN_SUMMARY, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("[train] done in %.1fs; checkpoint=%s summary=%s" %
          (wall, out["checkpoint"], TRAIN_SUMMARY), flush=True)
    print("TRAIN_RL_SUMMARY " + json.dumps(
        {"initial_eval": out["initial_eval"],
         "final_eval": out["final_eval"],
         "steps": out["steps"], "wall_s": wall}, default=str), flush=True)
    return 0


def _lr_tag(lr):
    return ("%g" % float(lr)).replace(".", "p").replace("-", "m")


def stage_sweep(args):
    import torch
    from blackbox.ladder_model import LadderConfig
    from blackbox.rl_environments import train_rl_environments
    torch.set_num_threads(int(args.threads))
    os.makedirs(TESTDIR, exist_ok=True)
    if not os.path.exists(ROLL):
        raise FileNotFoundError("missing captured rollouts: %s (run capture)" %
                                ROLL)
    with open(ROLL, "rb") as f:
        rollouts = pickle.load(f)
    static = load_static()
    cfg = LadderConfig(
        n_embd=static.n_embd, n_embd_in=static.n_embd,
        act_dim=static.n_embd, mid_dim=static.n_embd,
        last_dim=static.n_embd, d_model=args.d_model,
        n_heads=args.n_heads, d_ff=None)
    lrs = [float(x.strip()) for x in args.lrs.split(",") if x.strip()]
    print("[sweep] rollouts=%d envs=%s lrs=%s steps=%d device=%s" %
          (len(rollouts), sorted({r["env_name"] for r in rollouts}),
           lrs, args.steps, args.device), flush=True)
    results = []
    for li, lr in enumerate(lrs):
        tag = _lr_tag(lr)
        ckpt = os.path.join(TESTDIR, "ladder_rl_envs_lr%s.pt" % tag)
        metrics = os.path.join(TESTDIR, "rl_envs_metrics_lr%s.jsonl" % tag)
        summary_p = os.path.join(TESTDIR, "rl_envs_train_lr%s.json" % tag)
        print("\n[sweep %d/%d] === lr=%g tag=%s ===" %
              (li + 1, len(lrs), lr, tag), flush=True)
        stats = train_rl_environments(
            rollouts, static, ladder=None, config=cfg,
            steps=args.steps, positions_per_env=args.positions_per_env,
            group_size=args.group_size, top_m=args.top_m,
            temperature=args.temperature, lr=lr,
            lam_bias=args.lam_bias, entropy_coef=args.entropy_coef,
            max_len=args.max_len, grad_clip=args.grad_clip,
            min_pg=args.min_pg, random_head_std=args.random_head_std,
            device=args.device, seed=args.seed,
            eval_every=args.eval_every, eval_max_entries=args.eval_max,
            save_path=ckpt, metrics_path=metrics,
            save_every=0, micro_batch=args.micro_batch,
            max_tokens_per_batch=args.max_tokens_per_batch,
            verbose=True)
        ladder = stats.pop("ladder")
        del ladder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out = dict(stats)
        out["lr"] = lr
        out["tag"] = tag
        out["checkpoint"] = ckpt
        out["metrics"] = metrics
        out["static"] = STATIC
        out["model"] = MODEL
        # best val loss / accuracy from the metrics JSONL
        evals = []
        if os.path.exists(metrics):
            with open(metrics) as f:
                for line in f:
                    e = json.loads(line)
                    if e.get("event") == "eval" and e.get("tag") == "val":
                        evals.append(e)
        if evals:
            best_loss = min(evals, key=lambda e: e["loss"])
            best_acc = max(evals, key=lambda e: (e["accuracy"], -e["loss"]))
            out["best_val_loss"] = {"step": best_loss["step"],
                                    "loss": best_loss["loss"],
                                    "accuracy": best_loss["accuracy"]}
            out["best_val_acc"] = {"step": best_acc["step"],
                                   "loss": best_acc["loss"],
                                   "accuracy": best_acc["accuracy"]}
        with open(summary_p, "w") as f:
            json.dump(out, f, indent=2, default=str)
        results.append({
            "lr": lr, "tag": tag,
            "initial_loss": out["initial_eval"]["loss"],
            "initial_acc": out["initial_eval"]["accuracy"],
            "final_loss": out["final_eval"]["loss"],
            "final_acc": out["final_eval"]["accuracy"],
            "best_val_loss": out.get("best_val_loss"),
            "best_val_acc": out.get("best_val_acc"),
            "wall_s": out["wall_s"],
            "checkpoint": ckpt,
            "metrics": metrics,
            "summary": summary_p,
        })
        print("[sweep %d/%d] lr=%g initial loss=%.4f acc=%.3f -> "
              "final loss=%.4f acc=%.3f best_loss=%s best_acc=%s" %
              (li + 1, len(lrs), lr,
               out["initial_eval"]["loss"], out["initial_eval"]["accuracy"],
               out["final_eval"]["loss"], out["final_eval"]["accuracy"],
               out.get("best_val_loss"), out.get("best_val_acc")), flush=True)
    sweep_p = os.path.join(TESTDIR, "rl_envs_lr_sweep.json")
    with open(sweep_p, "w") as f:
        json.dump({"lrs": lrs, "steps": args.steps,
                   "results": results}, f, indent=2, default=str)
    print("\nSWEEP_SUMMARY " + json.dumps(
        {"lrs": lrs, "steps": args.steps, "results": results},
        default=str), flush=True)
    print("[sweep] saved %s" % sweep_p, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Adastra Option-2 ladder RL on procedural environments")
    ap.add_argument("stage", choices=["capture", "train", "sweep"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--format", default=None,
                    help="force native/json/xml for all episodes (default random)")
    ap.add_argument("--envs", default=None)
    ap.add_argument("--environment", default=None)
    ap.add_argument("--capture-timeout", type=float, default=180.0)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    # RL hyperparameters
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lrs", default="1e-5,3e-5,1e-4,3e-4,1e-3",
                    help="comma-separated learning rates for sweep")
    ap.add_argument("--positions-per-env", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--lam-bias", type=float, default=1e-4)
    ap.add_argument("--entropy-coef", type=float, default=1e-3)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--min-pg", type=float, default=0.02)
    ap.add_argument("--random-head-std", type=float, default=0.01)
    ap.add_argument("--fresh-zero", action="store_true")
    ap.add_argument("--init-ladder", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-max", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--n-saves", type=int, default=0,
                    help="also save N step checkpoints uniformly spread "
                         "over the run (ladder_rl_envs_step_XXXX.pt)")
    ap.add_argument("--micro-batch", type=int, default=8,
                    help="gradient-accumulation micro-batch size across envs")
    ap.add_argument("--max-tokens-per-batch", type=int, default=None,
                    help="cap padded tokens (B*T) per micro-batch; default "
                         "micro_batch*8192")
    args = ap.parse_args()
    os.makedirs(TESTDIR, exist_ok=True)
    if args.stage == "capture":
        return stage_capture(args)
    if args.stage == "sweep":
        return stage_sweep(args)
    return stage_train(args)


if __name__ == "__main__":
    sys.exit(main())
