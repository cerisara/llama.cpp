#!/usr/bin/env python3
"""Merge captured rollout parts into the final 100-environment RL dataset."""
import argparse
import json
import os
import pickle
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--parts", nargs="+", required=True,
                    help="rollouts.pkl files in environment order")
    ap.add_argument("--delete-parts", action="store_true",
                    help="remove rl_envs_100_part* capture dirs after merging")
    args = ap.parse_args()
    rollouts = []
    summaries = []
    for p in args.parts:
        print("[merge] loading", p, flush=True)
        with open(p, "rb") as f:
            part = pickle.load(f)
        rollouts.extend(part)
        del part
        cap = os.path.join(os.path.dirname(p), "rl_envs_capture.json")
        if os.path.exists(cap):
            with open(cap) as f:
                summaries.append(json.load(f))
    envs = [r["env_name"] for r in rollouts]
    if len(envs) != 100 or len(set(envs)) != 100:
        raise SystemExit("expected 100 unique envs, got %d (%d unique)" %
                         (len(envs), len(set(envs))))
    os.makedirs(args.out_dir, exist_ok=True)
    out_roll = os.path.join(args.out_dir, "rl_envs_rollouts.pkl")
    print("[merge] writing %s (%d rollouts, %.1f GB)" %
          (out_roll, len(rollouts),
           sum(r["lmid"].nbytes + r["llast"].nbytes for r in rollouts) / 1e9),
          flush=True)
    with open(out_roll, "wb") as f:
        pickle.dump(rollouts, f, protocol=pickle.HIGHEST_PROTOCOL)
    out_episodes = os.path.join(args.out_dir, "rl_envs_episodes.jsonl")
    with open(out_episodes, "wb") as w:
        for p in args.parts:
            ep = os.path.join(os.path.dirname(p), "rl_envs_episodes.jsonl")
            if os.path.exists(ep):
                with open(ep, "rb") as r:
                    w.write(r.read())
    episodes = []
    for s in summaries:
        episodes.extend(s.get("episodes", []))
    starts = [s.get("server_startup_s", 0.0) for s in summaries]
    summary = {
        "n_envs": len(rollouts),
        "envs": envs,
        "seeds": [int(r["seed"]) for r in rollouts],
        "server_startup_s": max(starts) if starts else None,
        "server_startup_s_parts": starts,
        "static": os.path.join(
            os.environ.get("BB_XP",
                           "/lus/home/CT10/cad18201/ccerisara/xp"),
            "data", "nemo95b.static.npz"),
        "ctx": 32768,
        "seed": 0,
        "noise_scale": 1.0,
        "episodes": episodes,
        "total_tokens": int(sum(len(r["tokens"]) for r in rollouts)),
        "rollouts_path": out_roll,
        "episodes_jsonl": out_episodes,
        "parts": args.parts,
    }
    out_cap = os.path.join(args.out_dir, "rl_envs_capture.json")
    with open(out_cap, "w") as f:
        json.dump(summary, f, indent=2)
    print("[merge] wrote %s: %d envs total_tokens=%d seeds=%d..%d" %
          (out_cap, len(envs), summary["total_tokens"],
           min(summary["seeds"]), max(summary["seeds"])), flush=True)
    if args.delete_parts:
        for p in args.parts:
            d = os.path.dirname(os.path.abspath(p))
            if os.path.basename(d).startswith("rl_envs_100_part"):
                shutil.rmtree(d, ignore_errors=True)
                print("[merge] removed part dir", d, flush=True)


if __name__ == "__main__":
    main()
