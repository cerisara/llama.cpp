"""Train the 2-layer transformer ladder on captured rollouts (PyTorch).

Inputs are capture_inline disk logs (same gzip framing as read_activs.py):
rows of l_out-19 (Lmid) and result_norm (Llast) plus token ids.  The ladder
looks up frozen backbone token embeddings, predicts a bias added to Llast and
minimises the next-token cross-entropy under the frozen LM head (masked to the
generated rows by default, matching the existing ladder objective).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import capture_log
from .ladder_model import (LadderConfig, TransformerLadderNumpy,
                           TransformerLadderTorch, load_ladder, make_ladder,
                           resolve_config, save_ladder)
from .static_weights import (StaticWeights, extract_static_weights,
                             load_static_weights)

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None


def _require_torch():
    if torch is None:
        raise ImportError("training requires PyTorch (torch is not installed)")
    return torch


def load_rollout_file(path: str, im_end: int = capture_log.IM_END,
                      loss_scope: str = "gen",
                      drop_dummy: bool = True) -> Dict[str, Any]:
    rec = capture_log.read_rollout_full(path, 0, im_end=im_end)
    if not drop_dummy:
        pass  # read_rollout_full already drops the auto probe
    tokens = np.asarray(rec["tokens"], dtype=np.int64)
    targets = np.asarray(rec["targets"], dtype=np.int64)
    lrows = np.asarray(rec["lrows"], dtype=np.float32)
    nrows = np.asarray(rec["nrows"], dtype=np.float32)
    mask = np.asarray(rec["loss_mask"], dtype=bool)
    if loss_scope == "all":
        mask = np.ones_like(mask, dtype=bool)
    elif loss_scope not in ("gen", "generated"):
        raise ValueError("loss_scope must be 'gen' or 'all'")
    return {
        "path": path,
        "tokens": tokens,
        "targets": targets,
        "lrows": lrows,
        "nrows": nrows,
        "loss_mask": mask,
        "prompt_ids": rec.get("prompt_ids", []),
        "n_prompt": int(rec.get("n_prompt", 0)),
        "n_gen": int(rec.get("n_gen", len(tokens))),
        "gen_start": int(rec.get("gen_start", 0)),
    }


def load_rollouts(paths, im_end: int = capture_log.IM_END,
                  loss_scope: str = "gen") -> List[Dict[str, Any]]:
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    rollouts = []
    for p in paths:
        if isinstance(p, dict):
            rollouts.append(p)
            continue
        p = str(p)
        if os.path.isdir(p):
            files = sorted(os.path.join(p, f) for f in os.listdir(p)
                           if f.endswith((".bin", ".log", ".activs")))
            for f in files:
                rollouts.append(load_rollout_file(f, im_end=im_end,
                                                  loss_scope=loss_scope))
        else:
            rollouts.append(load_rollout_file(p, im_end=im_end,
                                              loss_scope=loss_scope))
    if not rollouts:
        raise ValueError("no rollouts loaded")
    return rollouts


def _make_batch(rollouts, static: StaticWeights, device, dtype=None):
    if dtype is None:
        dtype = torch.float32
    B = len(rollouts)
    Tmax = max(len(r["tokens"]) for r in rollouts)
    cfg = None
    # dims inferred from data (stored on first rollout if present)
    mid_dim = np.asarray(rollouts[0]["lrows"]).shape[1]
    last_dim = np.asarray(rollouts[0]["nrows"]).shape[1]
    ids = torch.zeros((B, Tmax), dtype=torch.long, device=device)
    lmid = torch.zeros((B, Tmax, mid_dim), dtype=dtype, device=device)
    llast = torch.zeros((B, Tmax, last_dim), dtype=dtype, device=device)
    targets = torch.zeros((B, Tmax), dtype=torch.long, device=device)
    mask = torch.zeros((B, Tmax), dtype=torch.bool, device=device)
    for b, r in enumerate(rollouts):
        T = len(r["tokens"])
        ids[b, :T] = torch.as_tensor(np.asarray(r["tokens"], dtype=np.int64),
                                     device=device)
        lmid[b, :T] = torch.as_tensor(np.asarray(r["lrows"], dtype=np.float32),
                                      device=device)
        llast[b, :T] = torch.as_tensor(np.asarray(r["nrows"], dtype=np.float32),
                                       device=device)
        targets[b, :T] = torch.as_tensor(np.asarray(r["targets"], dtype=np.int64),
                                         device=device)
        mask[b, :T] = torch.as_tensor(np.asarray(r["loss_mask"], dtype=bool),
                                      device=device)
    emb_np = static.token_embd[np.asarray(ids.detach().cpu().numpy(),
                                          dtype=np.int64)]
    x = torch.as_tensor(np.ascontiguousarray(emb_np), dtype=dtype,
                        device=device)
    return {"x": x, "lmid": lmid, "llast": llast, "targets": targets,
            "mask": mask, "ids": ids}


def _out_weight_torch(static: StaticWeights, device, dtype=None):
    if dtype is None:
        dtype = torch.float32
    w = np.ascontiguousarray(static.output)
    return torch.as_tensor(w, dtype=dtype, device=device)


def _ce_loss_rows(hidden: torch.Tensor, targets: torch.Tensor,
                  out_w: torch.Tensor, chunk_tokens: int = 0):
    # hidden (N,D), targets (N,), returns per-row nll (N,)
    N = hidden.shape[0]
    if N == 0:
        return hidden.new_zeros((0,))
    if not chunk_tokens or chunk_tokens >= N:
        logits = hidden @ out_w.T
        return F.cross_entropy(logits, targets, reduction="none")
    parts = []
    for s in range(0, N, chunk_tokens):
        e = min(N, s + chunk_tokens)
        logits = hidden[s:e] @ out_w.T
        parts.append(F.cross_entropy(logits, targets[s:e], reduction="none"))
    return torch.cat(parts, dim=0)


def train_ladder(rollouts, static_weights: StaticWeights, ladder=None,
                 config=None, epochs: int = 1, batch_size: int = 1,
                 lr: float = 1e-3, device=None, lam: float = 0.0,
                 seed: int = 0, max_steps: Optional[int] = None,
                 chunk_tokens: int = 0, save_path: Optional[str] = None,
                 save_optimizer: bool = False, loss_scope: str = "gen",
                 verbose: bool = True) -> Dict[str, Any]:
    torch = _require_torch()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if isinstance(rollouts, (str, os.PathLike)) or (
            rollouts and isinstance(rollouts[0], str)):
        rollouts = load_rollouts(rollouts, loss_scope=loss_scope)
    elif rollouts and "tokens" not in rollouts[0]:
        rollouts = load_rollouts(rollouts, loss_scope=loss_scope)
    if not rollouts:
        raise ValueError("no rollouts")
    if ladder is None:
        if config is None:
            config = LadderConfig(
                n_embd=static_weights.n_embd,
                n_embd_in=static_weights.n_embd,
                act_dim=static_weights.n_embd,
                mid_dim=static_weights.n_embd,
                last_dim=static_weights.n_embd,
            )
        ladder = make_ladder(config, backend="torch", seed=seed)
    if TransformerLadderTorch is None or not isinstance(ladder, TransformerLadderTorch):
        raise TypeError("train_ladder needs a torch ladder model")
    ladder.to(device)
    ladder.train()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out_w = _out_weight_torch(static_weights, device, torch.float32)
    opt = torch.optim.Adam(ladder.parameters(), lr=lr)
    history = []
    total_loss_num = 0.0
    total_loss_den = 0
    steps = 0
    stopped = False
    for ep in range(int(epochs)):
        order = list(range(len(rollouts)))
        random.shuffle(order)
        ep_loss_num = 0.0
        ep_loss_den = 0
        for i in range(0, len(order), max(1, int(batch_size))):
            if max_steps is not None and steps >= max_steps:
                stopped = True
                break
            bidx = order[i:i + max(1, int(batch_size))]
            batch = _make_batch([rollouts[j] for j in bidx], static_weights,
                                device)
            opt.zero_grad()
            bias = ladder(batch["x"], batch["lmid"], batch["llast"])
            hidden = batch["llast"] + bias
            mask = batch["mask"]
            h_masked = hidden[mask]
            t_masked = batch["targets"][mask]
            b_masked = bias[mask]
            if h_masked.shape[0] == 0:
                continue
            nll_rows = _ce_loss_rows(h_masked, t_masked, out_w, chunk_tokens)
            ce = nll_rows.mean()
            loss = ce
            if lam:
                loss = loss + lam * (b_masked ** 2).sum() / max(
                    1, h_masked.shape[0])
            loss.backward()
            opt.step()
            nrows = int(h_masked.shape[0])
            total_loss_num += float(ce.detach().item()) * nrows
            total_loss_den += nrows
            ep_loss_num += float(ce.detach().item()) * nrows
            ep_loss_den += nrows
            steps += 1
        ep_loss = ep_loss_num / max(1, ep_loss_den)
        history.append({"epoch": ep + 1, "steps": steps,
                        "loss": ep_loss})
        if verbose:
            print("epoch %d/%d steps=%d loss=%.6f" %
                  (ep + 1, epochs, steps, ep_loss), flush=True)
        if stopped:
            break
    stats = {
        "epochs": int(epochs),
        "steps": steps,
        "loss": total_loss_num / max(1, total_loss_den),
        "history": history,
        "ladder": ladder,
        "device": str(device),
    }
    if save_path:
        meta = {
            "static_meta": static_weights.metadata,
            "train": {"epochs": int(epochs), "steps": steps,
                      "loss": stats["loss"], "lr": lr, "lam": lam,
                      "seed": seed, "loss_scope": loss_scope},
        }
        save_ladder(ladder, save_path, extra=meta)
        if save_optimizer:
            try:
                torch.save({"optimizer": opt.state_dict(),
                            "meta": meta}, save_path + ".opt")
            except Exception as e:
                if verbose:
                    print("warning: could not save optimizer state:", e)
    ladder.eval()
    return stats


def _rollout_eval_numpy(ladder, static: StaticWeights, r):
    tokens = np.asarray(r["tokens"], dtype=np.int64)
    targets = np.asarray(r["targets"], dtype=np.int64)
    lmid = np.asarray(r["lrows"], dtype=np.float32)
    llast = np.asarray(r["nrows"], dtype=np.float32)
    x = static.embed_float32(tokens)
    bias = np.asarray(ladder(x, lmid, llast), dtype=np.float32)
    biased_hidden = llast + bias
    plain_logits = static.logits(llast)
    biased_logits = static.logits(biased_hidden)
    # stable log-softmax picked target
    def picked_ll(logits):
        m = np.max(logits, axis=-1, keepdims=True)
        lse = m[..., 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
        picked = logits[np.arange(len(targets)), targets]
        return picked - lse
    ll_b = picked_ll(biased_logits)
    ll_p = picked_ll(plain_logits)
    argmax_p = np.argmax(plain_logits, axis=-1)
    argmax_b = np.argmax(biased_logits, axis=-1)
    margin_b = static.logits_topk(biased_hidden)[4]
    return {
        "ll_biased": ll_b, "ll_plain": ll_p,
        "argmax_plain": argmax_p, "argmax_biased": argmax_b,
        "margin": np.asarray(margin_b),
        "targets": targets, "loss_mask": np.asarray(r["loss_mask"], dtype=bool),
        "n_prompt": int(r.get("n_prompt", 0)),
    }


def _rollout_eval_torch(ladder, static: StaticWeights, r, device,
                        out_w, chunk_tokens=0):
    tokens = np.asarray(r["tokens"], dtype=np.int64)
    targets = np.asarray(r["targets"], dtype=np.int64)
    lmid = np.asarray(r["lrows"], dtype=np.float32)
    llast = np.asarray(r["nrows"], dtype=np.float32)
    x_np = static.embed_float32(tokens)
    x = torch.as_tensor(np.ascontiguousarray(x_np), dtype=torch.float32,
                        device=device)[None]
    lm = torch.as_tensor(np.ascontiguousarray(lmid), dtype=torch.float32,
                         device=device)[None]
    ll = torch.as_tensor(np.ascontiguousarray(llast), dtype=torch.float32,
                         device=device)[None]
    with torch.no_grad():
        bias = ladder(x, lm, ll)[0]
        biased_hidden = ll[0] + bias
        plain_hidden = ll[0]
        # chunk over rows to avoid giant vocab matrices
        N = biased_hidden.shape[0]
        ll_b = []
        ll_p = []
        arg_b = []
        arg_p = []
        margin = []
        idx_t = torch.as_tensor(targets, dtype=torch.long, device=device)
        step_n = chunk_tokens if chunk_tokens and chunk_tokens > 0 else N
        for s in range(0, N, max(1, step_n)):
            e = min(N, s + max(1, step_n))
            lb = biased_hidden[s:e] @ out_w.T
            lp = plain_hidden[s:e] @ out_w.T
            ll_b.append(F.cross_entropy(lb, idx_t[s:e], reduction="none"))
            ll_p.append(F.cross_entropy(lp, idx_t[s:e], reduction="none"))
            arg_b.append(torch.argmax(lb, dim=-1))
            arg_p.append(torch.argmax(lp, dim=-1))
            vals, _ = torch.topk(lb, k=2, dim=-1)
            margin.append(vals[:, 0] - vals[:, 1])
        ll_b = torch.cat(ll_b).cpu().numpy() if ll_b else np.zeros(0)
        ll_p = torch.cat(ll_p).cpu().numpy() if ll_p else np.zeros(0)
        arg_b = torch.cat(arg_b).cpu().numpy() if arg_b else np.zeros(0)
        arg_p = torch.cat(arg_p).cpu().numpy() if arg_p else np.zeros(0)
        margin = torch.cat(margin).cpu().numpy() if margin else np.zeros(0)
    return {
        "ll_biased": -ll_b, "ll_plain": -ll_p,
        "argmax_plain": arg_p, "argmax_biased": arg_b,
        "margin": margin, "targets": targets,
        "loss_mask": np.asarray(r["loss_mask"], dtype=bool),
        "n_prompt": int(r.get("n_prompt", 0)),
    }


def evaluate_ladder(ladder, rollouts, static_weights: StaticWeights,
                    device=None, batch_size: int = 1,
                    chunk_tokens: int = 0,
                    loss_scope: str = "gen") -> Dict[str, Any]:
    if isinstance(rollouts, (str, os.PathLike)) or (
            rollouts and isinstance(rollouts[0], str)):
        rollouts = load_rollouts(rollouts, loss_scope=loss_scope)
    elif rollouts and "tokens" not in rollouts[0]:
        rollouts = load_rollouts(rollouts, loss_scope=loss_scope)
    if not rollouts:
        raise ValueError("no rollouts")
    is_torch = (TransformerLadderTorch is not None and
                isinstance(ladder, TransformerLadderTorch))
    if is_torch:
        torch = _require_torch()
        if device is None:
            device = next(ladder.parameters()).device
        device = torch.device(device)
        ladder.eval()
        out_w = _out_weight_torch(static_weights, device, torch.float32)
    results = []
    for r in rollouts:
        if is_torch:
            results.append(_rollout_eval_torch(ladder, static_weights, r,
                                               device, out_w, chunk_tokens))
        else:
            results.append(_rollout_eval_numpy(ladder, static_weights, r))
    pad_names = ("ll_biased", "ll_plain", "argmax_plain", "argmax_biased",
                 "margin", "targets", "loss_mask")
    all_ll_b, all_ll_p, all_ab, all_ap, all_m = [], [], [], [], []
    acc_hits = 0
    acc_tot = 0
    mism = 0
    mism_prompt = 0
    n_prompt_pos = 0
    mism_gen = 0
    n_gen_pos = 0
    toks = 0
    for res in results:
        N = len(res["targets"])
        mask = res.get("loss_mask")
        if mask is None or not np.any(mask):
            mask = np.ones(N, dtype=bool)
        targets = res["targets"]
        ab = res["argmax_biased"]
        ap = res["argmax_plain"]
        ll_b = res["ll_biased"]
        ll_p = res["ll_plain"]
        all_ll_b.append(ll_b[mask])
        all_ll_p.append(ll_p[mask])
        all_ab.append(ab[mask])
        all_ap.append(ap[mask])
        all_m.append(res["margin"][mask])
        acc_hits += int(np.sum(ab[mask] == targets[mask]))
        acc_tot += int(np.sum(mask))
        mm = ab != ap
        mism += int(np.sum(mm))
        toks += N
        npt = int(res.get("n_prompt",
                          res.get("n_prompt", 0)) or 0)
        idx = np.arange(N)
        if npt > 0:
            pm = idx < npt
            gm = ~pm
        else:
            gm = np.zeros(N, dtype=bool)
            pm = np.ones(N, dtype=bool)
        mism_prompt += int(np.sum(mm & pm))
        n_prompt_pos += int(np.sum(pm))
        mism_gen += int(np.sum(mm & gm))
        n_gen_pos += int(np.sum(gm))
    if all_ll_b:
        ll_b = np.concatenate(all_ll_b) if any(len(x) for x in all_ll_b) else np.zeros(0)
        ll_p = np.concatenate(all_ll_p) if any(len(x) for x in all_ll_p) else np.zeros(0)
        ms = np.concatenate(all_m) if any(len(x) for x in all_m) else np.zeros(0)
    else:
        ll_b = ll_p = ms = np.zeros(0)
    # torch loss returns logprob via cross_entropy negative -> ll_b matched
    # numpy returns logprob too; plain field is ll_plain (logprob not loss)
    n = max(1, acc_tot)
    return {
        "target_accuracy": acc_hits / n,
        "accuracy": acc_hits / n,
        "target_logloss": float(-np.mean(ll_b)) if ll_b.size else float("nan"),
        "logloss": float(-np.mean(ll_b)) if ll_b.size else float("nan"),
        "plain_logloss": float(-np.mean(ll_p)) if ll_p.size else float("nan"),
        "margin_mean": float(np.mean(ms)) if ms.size else float("nan"),
        "top1_margin_mean": float(np.mean(ms)) if ms.size else float("nan"),
        "mismatch_rate": mism / max(1, toks),
        "mismatch_rate_prompt": (mism_prompt / max(1, n_prompt_pos)),
        "mismatch_rate_gen": (mism_gen / max(1, n_gen_pos)),
        "mismatch_count": mism,
        "n_tokens": toks,
        "n_loss_tokens": acc_tot,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train/eval the black-box transformer ladder")
    ap.add_argument("activs", nargs="*", help="capture_inline logs or directories")
    ap.add_argument("--static", default=None, help="static weights .npz")
    ap.add_argument("--model", default=None, help="GGUF model to extract static weights")
    ap.add_argument("--static-out", default=None,
                    help="where to cache extracted static weights")
    ap.add_argument("--out", default=None, help="output ladder checkpoint")
    ap.add_argument("--ladder", default=None, help="load existing ladder checkpoint")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--im-end", type=int, default=capture_log.IM_END)
    ap.add_argument("--loss-scope", default="gen", choices=["gen", "all"])
    ap.add_argument("--save-optimizer", action="store_true")
    ap.add_argument("--chunk-tokens", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    args = ap.parse_args(argv)

    static_path = args.static
    if static_path is None:
        if not args.model:
            ap.error("provide --static or --model")
        static_path = args.static_out or (
            os.path.splitext(args.model)[0] + ".static.npz")
        if not os.path.exists(static_path):
            extract_static_weights(args.model, static_path)
    static = load_static_weights(static_path, args.model)
    rollouts = load_rollouts(args.activs, im_end=args.im_end,
                             loss_scope=args.loss_scope)
    ladder = None
    if args.ladder:
        ladder = load_ladder(args.ladder, device=args.device)
    if args.eval_only:
        if ladder is None:
            ap.error("--eval-only requires --ladder")
        res = evaluate_ladder(ladder, rollouts, static, device=args.device,
                              chunk_tokens=args.chunk_tokens,
                              loss_scope=args.loss_scope)
        print(json.dumps(res, indent=2))
        return 0
    config = None
    if args.d_model is not None or args.n_heads is not None or args.d_ff is not None:
        config = LadderConfig(n_embd=static.n_embd,
                              n_embd_in=static.n_embd,
                              act_dim=static.n_embd,
                              mid_dim=static.n_embd,
                              last_dim=static.n_embd,
                              d_model=args.d_model or 512,
                              n_heads=args.n_heads or 8,
                              d_ff=args.d_ff)
    stats = train_ladder(
        rollouts, static, ladder=ladder, config=config,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        device=args.device, lam=args.lam, seed=args.seed,
        max_steps=args.max_steps, chunk_tokens=args.chunk_tokens,
        save_path=args.out, save_optimizer=args.save_optimizer,
        loss_scope=args.loss_scope)
    model = stats.pop("ladder")
    out = dict(stats)
    if args.out:
        out["checkpoint"] = os.path.abspath(args.out)
    out["eval"] = evaluate_ladder(model, rollouts, static,
                                  device=args.device,
                                  chunk_tokens=args.chunk_tokens,
                                  loss_scope=args.loss_scope)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
