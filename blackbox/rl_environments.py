"""Multi-environment RL for the black-box transformer ladder (Option 2).

The procedural environments in :mod:`blackbox.environments` (100 total: the
original 20 plus 80 scaled workflow variants) are used as task sources.  For
every environment we render one reference episode, capture its backbone
activations once with ``capture_inline``, and build a pool of assistant-token
states.  RL then batches states from **all environments simultaneously** in
every update:

* state: a causal window of backbone token embeddings + ``l_out-K`` /
  ``result_norm`` rows ending at an assistant token position;
* action: next assistant token sampled from a restricted candidate set
  (top-M tokens of the current ladder policy plus the reference token);
* reward: 1 if the sampled action matches the environment reference token, else
  0 (optionally plus small environment-turn shaping in metadata);
* objective: unbiased REINFORCE with exact expected baseline ``p(gold)``,
  normalized for learning-rate stability, plus entropy bonus and bias L2.

This is an offline contextual-bandit view of the environments: the backbone is
frozen and the only trainable policy is the ladder bias added to ``result_norm``
before the frozen LM head.  It needs only one capture pass per environment and
then trains entirely on GPU, so all 100 environments advance together in each
step without paying one server prefill per token.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import capture_log
from .environments import (Episode, list_environments, make_environment,
                           validate_episode)
from .ladder_model import (LadderConfig, TransformerLadderTorch,
                           make_ladder, save_ladder, load_ladder)
from .static_weights import StaticWeights

try:  # pragma: no cover - torch is present on Adastra
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    F = None


def _require_torch():
    if torch is None:
        raise ImportError("RL training requires PyTorch")
    return torch


# ------------------------------------------------------------------ capture
def tokenize_episode_segments(server, ep: Episode,
                              fmt: Optional[str] = None
                              ) -> Tuple[List[int], List[int], List[Dict[str, Any]]]:
    """Tokenize an episode segment-by-segment; return ids + assistant targets.

    Returns ``(tokens, assistant_token_indices, segment_info)`` where
    ``assistant_token_indices`` are positions in ``tokens`` belonging to
    assistant messages (their next-token targets are the assistant actions).
    """
    tokens: List[int] = []
    assistant_idx: List[int] = []
    infos: List[Dict[str, Any]] = []
    for si, (role, text, is_asst) in enumerate(ep.render_segments(fmt)):
        ids = [int(t) for t in server.tokenize(text, parse_special=True)]
        if not ids:
            continue
        start = len(tokens)
        tokens.extend(ids)
        end = len(tokens)
        infos.append({"segment": si, "role": role, "is_assistant": bool(is_asst),
                      "start": start, "end": end, "n_tokens": end - start})
        if is_asst:
            assistant_idx.extend(range(start, end))
    return tokens, assistant_idx, infos


def capture_episode_rollout(server, ep: Episode, static: StaticWeights,
                            fmt: Optional[str] = None,
                            capture_timeout: float = 120.0,
                            request_timeout: float = 1800.0) -> Dict[str, Any]:
    """Capture full-sequence activations for one rendered episode."""
    tokens, assistant_idx, infos = tokenize_episode_segments(server, ep, fmt)
    if len(tokens) < 2:
        raise ValueError("episode %s/%s produced too few tokens" %
                         (ep.env_name, ep.seed))
    prompt_ids = tokens[:-1]
    # State rows 0..N-2 correspond to tokens 0..N-2 and predict tokens 1..N-1.
    r = server.complete_and_capture(
        prompt_ids, n_predict=1, cache_prompt=False,
        min_rows=len(prompt_ids), capture_timeout=capture_timeout,
        capture_poll=0.1, timeout=request_timeout)
    batch = r["capture"]
    triples = capture_log.filter_dummy_triples(getattr(batch, "triples", []))
    if not triples:
        raise capture_log.CaptureAlignmentError(
            "no capture triples for %s: %r" % (ep.env_name, batch))
    toks_c, lm_c, ll_c = capture_log.triples_to_sequence(
        triples, drop_dummy=False)
    if [int(x) for x in toks_c.tolist()] != [int(x) for x in prompt_ids]:
        raise capture_log.CaptureAlignmentError(
            "capture tokens mismatch for %s: captured %d vs prompt %d" %
            (ep.env_name, len(toks_c), len(prompt_ids)))
    if lm_c.shape != (len(prompt_ids), static.n_embd) or \
       ll_c.shape != (len(prompt_ids), static.n_embd):
        raise capture_log.CaptureAlignmentError(
            "capture rows shape mismatch for %s: %s %s expected (*,%d)" %
            (ep.env_name, lm_c.shape, ll_c.shape, static.n_embd))
    # Assistant action positions: target token index j -> state row j-1.
    state_pos: List[int] = []
    target_tok: List[int] = []
    for j in assistant_idx:
        if 1 <= j < len(tokens):
            state_pos.append(j - 1)
            target_tok.append(int(tokens[j]))
    rollout = {
        "env_name": ep.env_name,
        "seed": int(ep.seed),
        "format": ep.format,
        "tokens": np.asarray(tokens, dtype=np.int64),
        "lmid": lm_c.astype(np.float16),
        "llast": ll_c.astype(np.float16),
        "state_positions": np.asarray(state_pos, dtype=np.int64),
        "target_tokens": np.asarray(target_tok, dtype=np.int64),
        "segments": infos,
        "assistant_token_indices": assistant_idx,
        "metadata": ep.metadata,
        "capture_http_ms": float(r.get("http_ms", 0.0)),
        "capture_ms": float(r.get("capture_ms", 0.0)),
        "capture_bytes": int(r.get("capture_bytes", 0)),
        "server_startup_s": None,
    }
    return rollout


def capture_episodes(server, episodes: Sequence[Episode], static: StaticWeights,
                     fmt: Optional[str] = None,
                     verbose: bool = True,
                     spill_dir: Optional[str] = None,
                     **kwargs) -> List[Dict[str, Any]]:
    """Capture one reference rollout per episode.

    If *spill_dir* is given, each rollout is pickled to disk as soon as it is
    captured and only a light metadata stub is returned; this keeps the Python
    process RSS small while the backbone server is still running (the 95B
    server + a large rollouts list exceeds the 30 GB job limit).  The caller
    can reload the full rollouts after stopping the server.
    """
    out = []
    if spill_dir:
        os.makedirs(spill_dir, exist_ok=True)
    for i, ep in enumerate(episodes):
        t0 = time.time()
        rollout = capture_episode_rollout(server, ep, static, fmt=fmt, **kwargs)
        dt = time.time() - t0
        if verbose:
            print("[capture %02d/%02d] %-20s seed=%-6d tokens=%5d "
                  "assistant_tokens=%3d http=%.10fms cap=%.2fms %.1fs" % (
                      i + 1, len(episodes), ep.env_name, ep.seed,
                      len(rollout["tokens"]),
                      len(rollout["state_positions"]),
                      rollout["capture_http_ms"], rollout["capture_ms"], dt),
                  flush=True)
        if spill_dir:
            path = os.path.join(spill_dir, "%03d.pkl" % i)
            with open(path, "wb") as f:
                pickle.dump(rollout, f, protocol=pickle.HIGHEST_PROTOCOL)
            out.append({
                "__spill_path__": path,
                "env_name": rollout["env_name"],
                "seed": rollout["seed"],
                "format": rollout["format"],
                "tokens": len(rollout["tokens"]),
                "assistant_tokens": len(rollout["state_positions"]),
                "capture_http_ms": rollout["capture_http_ms"],
                "capture_ms": rollout["capture_ms"],
                "capture_bytes": rollout["capture_bytes"],
            })
            # Drop the large activation arrays before capturing the next env.
            del rollout
        else:
            out.append(rollout)
    return out


# ------------------------------------------------------------------- windows
def make_episodes_for_envs(seed: int = 0,
                           envs: Optional[Sequence[str]] = None,
                           noise_scale: float = 1.0,
                           fmt: Optional[str] = None) -> List[Episode]:
    names = list(envs) if envs is not None else list_environments()
    episodes = []
    for i, name in enumerate(names):
        ep = make_environment(name, seed=int(seed) + i,
                              noise_scale=noise_scale, fmt=fmt).generate()
        v = validate_episode(ep)
        if not v["ok"]:
            raise ValueError("invalid episode %s seed=%d: %s" %
                             (name, ep.seed, v["problems"]))
        episodes.append(ep)
    return episodes


def collect_entries(rollouts: Sequence[Dict[str, Any]], val_mod: int = 5,
                    max_val_per_env: int = 4):
    """Split assistant action positions into per-env train pools and val set."""
    by_env: Dict[str, List[Dict[str, Any]]] = {}
    for ri, r in enumerate(rollouts):
        for k, (pos, tgt) in enumerate(zip(r["state_positions"].tolist(),
                                            r["target_tokens"].tolist())):
            by_env.setdefault(r["env_name"], []).append(
                {"rollout": ri, "entry": k, "state_pos": int(pos),
                 "target": int(tgt)})
    train_pools: Dict[str, List[Dict[str, Any]]] = {}
    val_entries: List[Dict[str, Any]] = []
    for env in sorted(by_env):
        entries = by_env[env]
        if not entries:
            continue
        val_ids = set(range(0, len(entries), max(2, int(val_mod))))
        val = [dict(entries[i], env=env) for i in sorted(val_ids)
               if i < len(entries)]
        val = val[:max_val_per_env]
        val_set = {id(entries[i]) for i in range(len(entries))}  # placeholder
        val_keys = {(e["rollout"], e["entry"])
                    for e in val}
        train = [dict(e, env=env) for e in entries
                 if (e["rollout"], e["entry"]) not in val_keys]
        if not train:
            train = [dict(entries[0], env=env)]
        train_pools[env] = train
        val_entries.extend(val)
    return train_pools, val_entries


def collect_window_arrays(rollout: Dict[str, Any], state_pos: int,
                          max_len: int, static: StaticWeights):
    """Slice a causal window ending at *state_pos*; return CPU numpy arrays."""
    L = min(int(state_pos) + 1, int(max_len))
    s = int(state_pos) - L + 1
    e = int(state_pos) + 1
    ids = rollout["tokens"][s:e].astype(np.int64)
    lm = rollout["lmid"][s:e].astype(np.float32)
    ll = rollout["llast"][s:e].astype(np.float32)
    x = static.embed_float32(ids)
    return x, lm, ll, ids


def _entry_window_len(entry: Dict[str, Any], max_len: int) -> int:
    return max(1, min(int(entry["state_pos"]) + 1, int(max_len)))


def _chunk_entries_by_tokens(entries: Sequence[Dict[str, Any]],
                             max_len: int, max_count: int,
                             token_budget: Optional[int]
                             ) -> List[List[Dict[str, Any]]]:
    """Chunk length-sorted entries under a padded-token budget.

    A dense padded batch of size B costs B * T tokens where T is the longest
    window in the chunk.  Entries are sorted by descending window length, so
    adding shorter entries never increases T and the memory/compute cost of a
    chunk is simply ``len(chunk) * T``.  The budget therefore replaces the old
    fixed micro-batch count: e.g. a 65536-token budget gives B=8 at T=8192
    (same envelope as before) but B=1 at T=32768.
    """
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_T = 0
    max_count = max(1, int(max_count))
    for e in entries:
        L = _entry_window_len(e, max_len)
        if cur:
            T = max(cur_T, L)
            over_budget = (token_budget is not None and
                           T * (len(cur) + 1) > int(token_budget))
            if len(cur) >= max_count or over_budget:
                chunks.append(cur)
                cur, cur_T = [], 0
        if not cur:
            cur_T = L
        cur.append(e)
    if cur:
        chunks.append(cur)
    return chunks


def _make_padded_batch(entries: Sequence[Dict[str, Any]],
                       rollouts: Sequence[Dict[str, Any]],
                       static: StaticWeights, max_len: int,
                       device=None, array_dtype=np.float16):
    """Build a dense padded batch.

    The three big (B, T, n_embd) arrays are kept in fp16 by default (the
    captured lmid/llast rows are already fp16 and token_embd is fp16, so this
    is lossless w.r.t. the stored data) and upcast inside the ladder forward;
    halves both host and GPU footprint.
    """
    tc = _require_torch()
    B = len(entries)
    D = static.n_embd
    if np.dtype(array_dtype) not in (np.dtype(np.float16),
                                     np.dtype(np.float32)):
        raise ValueError("array_dtype must be float16 or float32, got %r" %
                         (array_dtype,))
    # Compute window lengths first so the padded arrays are allocated once.
    lens_list: List[int] = [_entry_window_len(e, max_len) for e in entries]
    T = max(lens_list) if lens_list else 0
    x_arr = np.zeros((B, T, D), dtype=array_dtype)
    lm_arr = np.zeros((B, T, D), dtype=array_dtype)
    ll_arr = np.zeros((B, T, D), dtype=array_dtype)
    lens = np.asarray(lens_list, dtype=np.int64)
    targets = np.zeros((B,), dtype=np.int64)
    envs: List[str] = []
    for b, (e, L) in enumerate(zip(entries, lens_list)):
        r = rollouts[e["rollout"]]
        state_pos = int(e["state_pos"])
        s = state_pos - int(L) + 1
        ee = state_pos + 1
        ids = r["tokens"][s:ee].astype(np.int64)
        x_arr[b, :L] = static.embed(ids)
        lm_arr[b, :L] = r["lmid"][s:ee]
        ll_arr[b, :L] = r["llast"][s:ee]
        targets[b] = int(e["target"])
        envs.append(e["env"])
    if device is None:
        device = "cpu"
    dev = tc.device(device)
    tdtype = tc.float16 if np.dtype(array_dtype) == np.dtype(np.float16) \
        else tc.float32
    return {
        "x": tc.as_tensor(x_arr, dtype=tdtype, device=dev),
        "lmid": tc.as_tensor(lm_arr, dtype=tdtype, device=dev),
        "llast": tc.as_tensor(ll_arr, dtype=tdtype, device=dev),
        "lengths": tc.as_tensor(lens, dtype=tc.long, device=dev),
        "targets": tc.as_tensor(targets, dtype=tc.long, device=dev),
        "envs": envs,
    }


def _last_rows(bias: "torch.Tensor", llast: "torch.Tensor",
               lengths: "torch.Tensor"):
    tc = _require_torch()
    B = bias.shape[0]
    idx = (lengths - 1).clamp_min(0)
    rows = tc.arange(B, device=bias.device)
    return bias[rows, idx], llast[rows, idx]


def _last_rows_llast(llast: "torch.Tensor", lengths: "torch.Tensor"):
    """Return the last valid llast row per entry as float32 (B, n_embd)."""
    tc = _require_torch()
    B = llast.shape[0]
    idx = (lengths - 1).clamp_min(0)
    rows = tc.arange(B, device=llast.device)
    return llast[rows, idx].float()


def _ladder_last_rows(ladder, batch):
    """Return (bias_last, h_last) using only the last valid row per entry.

    Uses ``ladder.forward_last`` when available (torch ladder) so the frozen
    head is only applied to the last row; falls back to a full forward for
    backends without it.
    """
    lengths = batch["lengths"]
    if hasattr(ladder, "forward_last"):
        return ladder.forward_last(batch["x"], batch["lmid"],
                                   batch["llast"], lengths)
    bias = ladder(batch["x"], batch["lmid"], batch["llast"])
    bias_last, _ = _last_rows(bias, batch["llast"], lengths)
    return bias_last, None


def _step_ckpt_path(save_path: str, step: int) -> str:
    d = os.path.dirname(os.path.abspath(save_path))
    stem = os.path.splitext(os.path.basename(save_path))[0]
    return os.path.join(d, "%s_step_%04d.pt" % (stem, int(step)))


def _out_weight(static: StaticWeights, device, dtype=None):
    tc = _require_torch()
    if dtype is None:
        dtype = tc.float32
    w = np.ascontiguousarray(static.output)
    return tc.as_tensor(w, dtype=dtype, device=dt_device(device))


def dt_device(device):
    tc = _require_torch()
    return tc.device(device)


# ------------------------------------------------------------- RL training
def evaluate_gold_positions(rollouts: Sequence[Dict[str, Any]],
                            static: StaticWeights, ladder,
                            entries: Sequence[Dict[str, Any]],
                            device="cpu", max_len: int = 8192,
                            out_w=None,
                            verbose: bool = True,
                            eval_chunk: int = 8,
                            max_tokens_per_batch: Optional[int] = None,
                            ) -> Dict[str, Any]:
    """Evaluate gold-token NLL / top-1 accuracy on held-out action positions."""
    if not entries:
        return {"n": 0, "loss": float("nan"), "accuracy": float("nan"),
                "per_env": {}}
    tc = _require_torch()
    if out_w is None:
        out_w = _out_weight(static, device)
    ladder.eval()
    nll_parts, pred_parts, tgt_parts, env_all = [], [], [], []
    chunk_entries_size = max(1, int(eval_chunk))
    # Group similar window lengths so short-context entries are not padded to
    # max_len when a long-context environment happens to be in the same chunk.
    entry_list = sorted(
        list(entries),
        key=lambda e: _entry_window_len(e, max_len),
        reverse=True)
    token_budget = (int(max_tokens_per_batch)
                    if max_tokens_per_batch
                    else chunk_entries_size * 8192)
    eval_chunks = _chunk_entries_by_tokens(entry_list, max_len,
                                           chunk_entries_size, token_budget)
    with tc.no_grad():
        for chunk_entries in eval_chunks:
            batch = _make_padded_batch(chunk_entries, rollouts, static,
                                       max_len, device)
            ll_last = _last_rows_llast(batch["llast"], batch["lengths"])
            bias_last, _ = _ladder_last_rows(ladder, batch)
            batch.pop("x", None)
            batch.pop("lmid", None)
            batch.pop("llast", None)
            hidden = ll_last + bias_last
            # chunk rows so the full-vocab logits matrix stays small
            nlls, preds = [], []
            chunk = 8
            for s in range(0, hidden.shape[0], chunk):
                h = hidden[s:s + chunk]
                logits = h @ out_w.T
                tgt = batch["targets"][s:s + chunk]
                nlls.append(F.cross_entropy(logits.float(), tgt,
                                            reduction="none").cpu())
                preds.append(logits.argmax(dim=-1).cpu())
            nll_parts.append(tc.cat(nlls).numpy())
            pred_parts.append(tc.cat(preds).numpy())
            tgt_parts.append(batch["targets"].cpu().numpy())
            env_all.extend(batch["envs"])
    nll = np.concatenate(nll_parts)
    pred = np.concatenate(pred_parts)
    targets = np.concatenate(tgt_parts)
    per_env: Dict[str, Dict[str, Any]] = {}
    for i, env in enumerate(env_all):
        d = per_env.setdefault(env, {"n": 0, "loss_sum": 0.0,
                                     "correct": 0})
        d["n"] += 1
        d["loss_sum"] += float(nll[i])
        d["correct"] += int(pred[i] == targets[i])
    for d in per_env.values():
        d["loss"] = d.pop("loss_sum") / max(1, d["n"])
        d["accuracy"] = d["correct"] / max(1, d["n"])
    out = {
        "n": int(len(targets)),
        "loss": float(np.mean(nll)),
        "accuracy": float(np.mean(pred == targets)),
        "per_env": per_env,
    }
    ladder.train()
    if verbose:
        print("[eval] n=%d loss=%.4f acc=%.3f" %
              (out["n"], out["loss"], out["accuracy"]), flush=True)
    return out


def train_rl_environments(rollouts: Sequence[Dict[str, Any]],
                          static: StaticWeights,
                          ladder=None,
                          config: Optional[LadderConfig] = None,
                          steps: int = 200,
                          positions_per_env: int = 1,
                          group_size: int = 4,
                          top_m: int = 16,
                          temperature: float = 1.5,
                          lr: float = 1e-3,
                          lam_bias: float = 1e-4,
                          entropy_coef: float = 1e-3,
                          max_len: int = 8192,
                          grad_clip: float = 1.0,
                          min_pg: float = 0.02,
                          random_head_std: float = 0.01,
                          device: str = "cpu",
                          seed: int = 0,
                          eval_every: int = 25,
                          eval_max_entries: int = 4,
                          save_path: Optional[str] = None,
                          metrics_path: Optional[str] = None,
                          save_every: int = 50,
                          chunk_eval: int = 8,
                          micro_batch: int = 8,
                          max_tokens_per_batch: Optional[int] = None,
                          n_saves: int = 0,
                          verbose: bool = True) -> Dict[str, Any]:
    """Run multi-environment policy-gradient RL on captured env rollouts."""
    tc = _require_torch()
    rng = random.Random(seed)
    np.random.seed(seed)
    tc.manual_seed(seed)
    if device is None:
        device = "cuda" if tc.cuda.is_available() else "cpu"
    dev = tc.device(device)
    if hasattr(tc, "set_num_threads") and dev.type == "cpu":
        # leave threads to caller if set; default safe
        pass
    if config is None:
        config = LadderConfig(
            n_embd=static.n_embd, n_embd_in=static.n_embd,
            act_dim=static.n_embd, mid_dim=static.n_embd,
            last_dim=static.n_embd, d_model=512, n_heads=8, d_ff=2048)
    if ladder is None:
        ladder = make_ladder(config, backend="torch", seed=seed)
        if random_head_std and random_head_std > 0:
            with tc.no_grad():
                ladder.head.weight.normal_(0.0, float(random_head_std))
                ladder.head.bias.zero_()
    elif not isinstance(ladder, TransformerLadderTorch):
        raise TypeError("train_rl_environments requires a torch ladder")
    ladder.to(dev)
    ladder.train()
    out_w = _out_weight(static, device, tc.float32)
    opt = tc.optim.Adam(ladder.parameters(), lr=lr)

    train_pools, val_entries = collect_entries(rollouts)
    env_names = sorted(train_pools.keys())
    if not env_names:
        raise ValueError("no trainable environment action positions")
    if len(val_entries) > eval_max_entries * max(1, len(env_names)):
        # keep eval bounded: first few per env
        seen: Dict[str, int] = {}
        bounded = []
        for e in val_entries:
            if seen.get(e["env"], 0) < eval_max_entries:
                bounded.append(e)
                seen[e["env"]] = seen.get(e["env"], 0) + 1
        val_entries = bounded
    metrics_fp = None
    if metrics_path:
        os.makedirs(os.path.dirname(os.path.abspath(metrics_path)),
                    exist_ok=True)
        metrics_fp = open(metrics_path, "w")

    def log_record(rec: Dict[str, Any]):
        if metrics_fp:
            metrics_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            metrics_fp.flush()
        if verbose:
            print(json.dumps(rec, ensure_ascii=False), flush=True)

    initial_eval = evaluate_gold_positions(
        rollouts, static, ladder, val_entries, device=dev, max_len=max_len,
        out_w=out_w, verbose=verbose, eval_chunk=chunk_eval,
        max_tokens_per_batch=max_tokens_per_batch)
    log_record({"event": "eval", "step": 0, "tag": "initial",
                **initial_eval})
    history = []
    t0 = time.time()
    last_eval = initial_eval
    mb = max(1, int(micro_batch or 1))
    token_budget = (int(max_tokens_per_batch) if max_tokens_per_batch
                    else mb * 8192)
    save_steps_set = set()
    if n_saves and int(n_saves) > 0 and int(steps) > 0:
        save_steps_set = {int(round(k * int(steps) / int(n_saves)))
                          for k in range(1, int(n_saves) + 1)}
    step_checkpoints: List[str] = []
    for step in range(1, int(steps) + 1):
        # Sample states from every environment simultaneously.
        entries: List[Dict[str, Any]] = []
        for env in env_names:
            pool = train_pools[env]
            for _ in range(max(1, int(positions_per_env))):
                entries.append(rng.choice(pool))
        rng.shuffle(entries)
        # Sort by causal window length so micro-batches group similar lengths
        # (saves both padded memory and attention compute on long-context envs).
        entries.sort(key=lambda e: _entry_window_len(e, max_len), reverse=True)
        # Chunk under a padded-token budget: B=8 at T=8192 (old envelope),
        # B=1 at T=32768 -> full 32k context fits on one GPU.
        chunks = _chunk_entries_by_tokens(entries, max_len, mb, token_budget)
        opt.zero_grad(set_to_none=True)
        total_B = len(entries)
        K = max(1, int(group_size))
        sum_loss = 0.0
        sum_pg = 0.0
        sum_reward = 0.0
        sum_gold_rate = 0.0
        sum_p_gold = 0.0
        sum_entropy = 0.0
        sum_bias_pen = 0.0
        p_gold_parts = []
        envs_all: List[str] = []
        for chunk_entries in chunks:
            if not chunk_entries:
                continue
            batch = _make_padded_batch(chunk_entries, rollouts, static,
                                       max_len, dev)
            Bc = len(chunk_entries)
            ll_last = _last_rows_llast(batch["llast"], batch["lengths"])
            bias_last, _ = _ladder_last_rows(ladder, batch)
            # free the inflated batch inputs before the backward pass
            batch.pop("x", None)
            batch.pop("lmid", None)
            batch.pop("llast", None)
            hidden = ll_last + bias_last
            gold = batch["targets"]
            # Select candidate action set from current policy top-M + gold token.
            with tc.no_grad():
                full_logits = hidden.detach() @ out_w.T
                k = max(1, int(top_m))
                top_idx = tc.topk(full_logits, k=k, dim=-1).indices
                cand_lists = []
                for i in range(Bc):
                    lst = [int(x) for x in top_idx[i].tolist()]
                    g = int(gold[i].item())
                    if g not in lst:
                        if lst:
                            lst[-1] = g
                        else:
                            lst = [g]
                    cand_lists.append(lst)
                cand_idx = tc.as_tensor(cand_lists, dtype=tc.long, device=dev)
                gold_pos = (cand_idx == gold[:, None]).float().argmax(dim=1)
            # Candidate logits (differentiable wrt hidden/ladder via gathered rows).
            w_cand = out_w[cand_idx]  # (Bc, M, D)
            cand_logits = tc.einsum("bd,bmd->bm", hidden, w_cand) \
                / float(temperature)
            logp = F.log_softmax(cand_logits, dim=-1)
            probs = logp.exp()
            with tc.no_grad():
                samples = tc.multinomial(
                    probs, num_samples=K, replacement=True)
                rewards = (samples == gold_pos[:, None]).float()
                p_gold = probs.gather(1, gold_pos[:, None])  # (Bc,1)
                # exact expected baseline p(gold); scale so saturated/policy-like
                # gradients remain numerically useful even when p_gold is small.
                scale = 1.0 / p_gold.clamp_min(float(min_pg))
                adv = (rewards - p_gold) * scale
            sampled_logp = logp.gather(1, samples)  # (Bc,K)
            # Normalize every loss term by the full (un-chunked) batch size so
            # accumulating gradients across micro-batches is exact.
            pg_loss_c = -(adv * sampled_logp).sum() / float(total_B * K)
            entropy_c = -(probs * logp).sum(dim=-1).sum() \
                / float(total_B)
            bias_pen_c = (bias_last ** 2).sum() \
                / float(total_B * static.n_embd)
            loss_c = pg_loss_c + float(lam_bias) * bias_pen_c \
                - float(entropy_coef) * entropy_c
            loss_c.backward()
            sum_loss += float(loss_c.detach().item())
            sum_pg += float(pg_loss_c.detach().item())
            sum_reward += float(rewards.sum().detach().item())
            sum_gold_rate += float(
                (rewards.sum(dim=1) > 0).float().sum().detach().item())
            sum_p_gold += float(p_gold.sum().detach().item())
            sum_entropy += float(
                (-(probs * logp).sum(dim=-1)).sum().detach().item())
            sum_bias_pen += float((bias_last ** 2).sum().detach().item())
            p_gold_parts.append(p_gold.detach().cpu().flatten())
            envs_all.extend(batch["envs"])
            del batch, bias_last, ll_last, hidden, logp, probs
        total_norm = tc.nn.utils.clip_grad_norm_(ladder.parameters(),
                                                 float(grad_clip))
        opt.step()
        pg_mean = sum_pg
        reward_mean = sum_reward / float(total_B * K)
        gold_rate = sum_gold_rate / float(total_B)
        p_gold_mean = sum_p_gold / float(total_B)
        p_gold_all = tc.cat(p_gold_parts) if p_gold_parts else tc.zeros(1)
        p_gold_median = float(p_gold_all.median().item())
        entropy_mean = sum_entropy / float(total_B)
        bias_pen_mean = sum_bias_pen / float(total_B * static.n_embd)
        rec = {
            "event": "step", "step": step,
            "loss": float(sum_loss),
            "pg_loss": float(pg_mean),
            "reward_mean": float(reward_mean),
            "gold_sampled_rate": float(gold_rate),
            "p_gold_mean": float(p_gold_mean),
            "p_gold_median": float(p_gold_median),
            "entropy": float(entropy_mean),
            "bias_l2": float(bias_pen_mean),
            "grad_norm": float(total_norm.item()
                               if hasattr(total_norm, "item") else total_norm),
            "envs": envs_all,
        }
        history.append(rec)
        if verbose and (step == 1 or step % 10 == 0 or step == steps):
            print("[rl] step=%4d loss=%.4f pg=%.4f reward=%.4f "
                  "p_gold=%.4f (med %.4f) ent=%.3f bias_l2=%.4f "
                  "grad=%.3f" %
                  (step, rec["loss"], rec["pg_loss"], reward_mean,
                   p_gold_mean, p_gold_median, rec["entropy"],
                   rec["bias_l2"], rec["grad_norm"]), flush=True)
        if eval_every and step % int(eval_every) == 0:
            ev = evaluate_gold_positions(
                rollouts, static, ladder, val_entries, device=dev,
                max_len=max_len, out_w=out_w, verbose=verbose,
                eval_chunk=chunk_eval, max_tokens_per_batch=token_budget)
            last_eval = ev
            log_record({"event": "eval", "step": step, "tag": "val",
                        **ev})
        save_extra = {
            "rl": {"step": step, "steps": step, "envs": env_names,
                   "lr": lr, "temperature": temperature,
                   "top_m": top_m, "group_size": group_size,
                   "max_len": max_len,
                   "max_tokens_per_batch": token_budget},
            "static_meta": static.metadata}
        if save_path and save_every and step % int(save_every) == 0:
            save_ladder(ladder, save_path, extra=save_extra)
        if save_path and step in save_steps_set:
            p = _step_ckpt_path(save_path, step)
            save_ladder(ladder, p, extra=save_extra)
            step_checkpoints.append(p)
            log_record({"event": "save", "step": step, "path": p})
        if metrics_fp:
            metrics_fp.flush()
    final_eval = evaluate_gold_positions(
        rollouts, static, ladder, val_entries, device=dev, max_len=max_len,
        out_w=out_w, verbose=verbose, eval_chunk=chunk_eval,
        max_tokens_per_batch=token_budget)
    log_record({"event": "eval", "step": int(steps), "tag": "final",
                **final_eval})
    if metrics_fp:
        metrics_fp.close()
    stats = {
        "steps": int(steps),
        "envs": env_names,
        "lr": lr,
        "temperature": temperature,
        "top_m": top_m,
        "group_size": group_size,
        "positions_per_env": positions_per_env,
        "max_len": max_len,
        "max_tokens_per_batch": token_budget,
        "save_steps": sorted(save_steps_set),
        "step_checkpoints": step_checkpoints,
        "wall_s": time.time() - t0,
        "initial_eval": initial_eval,
        "final_eval": final_eval,
        "history": history,
        "device": str(dev),
    }
    if save_path:
        save_ladder(ladder, save_path, extra={
            "rl": {k: v for k, v in stats.items()
                   if k not in ("history", "initial_eval", "final_eval")},
            "initial_eval": initial_eval,
            "final_eval": final_eval,
            "static_meta": static.metadata,
        })
    stats["ladder"] = ladder
    return stats


# --------------------------------------------------------------------- CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="RL ladder training on env rollouts")
    ap.add_argument("--rollouts", required=True,
                    help="pickle of captured env rollouts")
    ap.add_argument("--static", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--init-ladder", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--positions-per-env", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--top-m", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-tokens-per-batch", type=int, default=None)
    ap.add_argument("--n-saves", type=int, default=0)
    args = ap.parse_args(argv)
    tc = _require_torch()
    tc.set_num_threads(int(args.threads))
    from .static_weights import load_static_weights
    static = load_static_weights(args.static, args.model)
    with open(args.rollouts, "rb") as f:
        rollouts = pickle.load(f)
    ladder = load_ladder(args.init_ladder, device=args.device) \
        if args.init_ladder else None
    stats = train_rl_environments(
        rollouts, static, ladder=ladder, steps=args.steps, lr=args.lr,
        positions_per_env=args.positions_per_env, group_size=args.group_size,
        top_m=args.top_m, temperature=args.temperature, max_len=args.max_len,
        eval_every=args.eval_every, device=args.device, seed=args.seed,
        save_path=args.out, metrics_path=args.metrics,
        micro_batch=args.micro_batch,
        max_tokens_per_batch=args.max_tokens_per_batch,
        n_saves=args.n_saves)
    stats = {k: v for k, v in stats.items() if k != "ladder"}
    print(json.dumps({k: v for k, v in stats.items() if k != "history"},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
