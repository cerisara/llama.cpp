# AGENTS.md — patched llama.cpp (ladder research fork)

Not vanilla llama.cpp: the tree carries a capture/ladder patch and may be **in
use by live experiments**. Focus is **Option 2** (black-box prompt-rewrite
ladder in `blackbox/`); old Option 1 (in-graph ladder) is not used any more.

## 1. Option 2

Frozen quantized backbone served by `llama-server`; a Python 2-layer
**transformer ladder** runs on top: input `x = token_embd[tokens]` (no own
embedding); each layer = causal self-attn + causal cross-attn (layer 1 on
`l_out-19`, layer 2 on `result_norm`) + SwiGLU MLP, RoPE; a zero-init head
emits bias `b`; logits = `(result_norm + b) @ output.weight.T`.

**Protocol insight**: with `cache_prompt=true`, `--parallel 1`, exact token-id
prompts, `n_predict=1`, each step reports `prompt_n == 1` ⇒ a rejected token
costs **no extra backbone forward**. Server samples `y` (telemetry); Python
computes `y' = argmax((result_norm + b) @ W)` and accepts `y'`; the discarded
`y` was never decoded into KV, so next request decodes only `y'`. Matches greedy
biased logits token-for-token up to near-ties.

### Capture: mode A+ (`capture_inline` fork)

Generation+capture in one pass, in a separate worktree
`/home/xtof/git/llama.cpp_inline` (branch `capture_inline`, `build_inline/`).
Run from a clean dir (`: > layers2save`) with `DETSON_OFF=1`,
`CAPTURE_ACTIVS=/abs/activs.bin`, `LOGITS_ALL=1`, `-ngl 99 -c 8192 --parallel 1`.
Each ubatch appends gzip stored-deflate chunks `inp_tokens (1,n)`,
`l_out-19 (n,n_embd)`, `result_norm (n,n_embd)` (`blackbox/capture_log.py`).
Server splits prompts into several ubatches / dummy tokens: find the run whose
token counts sum to the prompt and verify IDs. `cache_prompt=false` for capture,
`true` for decode. Never put `<|im_end|>` in a stop list (EOS stops server;
stop string loses the row predicting it). Keep f16 KV (mode B used q8_0).

### Legacy modes (other fork consumers)

* **A** plain/in-graph: `luciole/b0.py gate/setup`, `xp_sqa*_base.py`; requires
  `DETSON_OFF=1` (else eval callback = ~6x slower prefill).
* **B** python shm: `xllamacpp.py` only client (`ring_buffer_demo` + sems);
  `layers2save` from **cwd**, newline-terminated, last node writable back;
  non-empty with no client hangs server; `LOGITS_ALL=1` for per-token rows.
* **C** `LADDER_CPP` (`'LADR'`, hot-reload, sources `../researchplm/ladder/`).
* Old Option 1 (`LADDER_BIN`, `'LADW'`, only `nemotron_h`/`qwen35`) is dropped.

### Build rules

`build/` (capture, hard-coded in `xllamacpp.py`), `build_g/` (graph, `b0.py`),
`build_inline/` (fork only); code is in `libllama.so`/`libggml*.so` in the same
dir. **Never relink a build dir whose server is running** (ld truncates in
place); build elsewhere or stop it, restart after relinking.

## 2. `blackbox/` map

| file                 | role                                                              |
| -------------------- | ----------------------------------------------------------------- |
| `static_weights.py`  | GGUF → `token_embd`/`output` npz; split GGUFs + 4-D shapes        |
| `ladder_model.py`    | 2-layer transformer ladder, numpy+torch, incremental KV state     |
| `capture_log.py`     | incremental `mark`/`read_since` reader of `CAPTURE_ACTIVS`        |
| `server.py`          | `InlineServer` run dir, env flags, token-id `/completion`, timings |
| `generate.py`        | `decode_prompt_rewrite()`, asserts `prompt_n == 1` per step       |
| `train.py`           | teacher-forced CE train + eval (acc/logloss/margin/mismatch)      |
| `gate.py` (`--unit`)| incremental==full, zero-init==plain, alignment, forced-mismatch   |
| `environments/`      | registry, 100 BFCL-style envs (20 original + `scaled.py` 20 domains × 4), JSON/XML |
| `rl_environments.py` | multi-env RL trainer (REINFORCE, `max_len=8192`, length-sorted micro-batches) |
| `adastra/`           | runners (`run_ladder_adastra.py`, `rl_envs_adastra.py`, `merge_rl_envs_100.py`, `bfcl_*`, `rl_envs_100_*.sh`) + full log `README.md` |

`python3 -m blackbox.gate --unit`; `python3 -m blackbox.environments selftest`.

## 3. Adastra ops (details in `blackbox/adastra/README.md`)

| item      | value                                                                      |
| --------- | -------------------------------------------------------------------------- |
| access    | only via lully: `~/piadastra/bin/adastra-run '<cmd>'`                      |
| submit    | `sbatch -A cad18201 -C MI250 -N 1 --gres=gpu:1 -c 8 --threads-per-core=1 --mem=30G` |
| GPU trap  | SHARED mode scales GPU count with fraction/memory; `--mem=100G` ⇒ 4 GPUs   |
| ROCm trap | don't set `HIP_VISIBLE_DEVICES` to physical id ⇒ silent CPU fallback (140 vs 18 ms/tok) |
| python    | venv on `anaconda3/2025.12-2` + rocm7.0 torch, numpy 2.3.5                |
| network   | login nodes only, proxy `http://proxy-l-adastra.cines.fr:3128`; compute nodes offline (download via `nohup` on login, not `sbatch`) |
| quota     | Lustre group quota: `grp_ccerisara` soft 29 GB / hard 30 GB (`lfs quota -g grp_ccerisara /lus/home`); applies to `~` **and** `$XP/data` (group-owned `grp_ccerisara`). `cad18201` group has 100/110 GB. Delete `server_run/activs.bin` (~24 KB/prompt token) after capture; capture writes ~5–8 GB. |
| code      | patched llama.cpp `~/llama_new` (`GGML_HIP=ON`, rocm-7.2.0); project root `.../ccerisara/` |
| load time | 53 GB NemoChonk cold 477–504 s (9 B 8 s) ⇒ use composite `xp` stage (one server all stages) |

## 4. Results & conclusions (`blackbox/adastra/README.md` has tables/IDs)

Capture → vanilla → train ladder (train=test) → Option-2 decode; ladder 22.03 M
params, zero-init head.

| backbone / box                    | vanilla | ladder | Option 2 | backend ms | Option 2 ms |
| --------------------------------- | ------: | -----: | -------: | ---------: | ----------: |
| qwen2.5-0.5b q5_k_m, laptop CPU   |  44.4 % |  100 % |    100 % |       —    |      91.9   |
| Qwen3.5-9B Q4_K_M, lully 16c CPU  |  59.3 % |  100 % |    100 % |      294   |     329     |
| Qwen3.5-9B Q4_K_M, 1× MI250X      |  59.3 % |  100 % |    100 % |       18.1 |      27.4   |
| NemoChonk-95B-A7B MoE, 1× MI250X  |  40.0 % |  100 % |    100 % |       24.3 |      32.2   |

* Prefix cache works: `prompt_n == 1` every step; mismatches repaired without
  extra backbone forward (22/54, 27/45 mismatches).
* Cost: ladder 4.0 ms, capture read 0.25 ms; full-vocab **head matmul**
  dominates on CPU (98–118 ms ⇒ 150–160 ms/tok, and NumPy starves server:
  HTTP 24→57 ms). Head+ladder on same GPU (fp32 ~3–4 GB) ⇒ overhead **≈ 8–9
  ms/tok**. Python-head vs server argmax 53/54 (Q6_K near-tie), 45/45 (Q8_0).
* Capture bug (`nemochonk_capture.patch`): tensor only marked `ggml_set_output()`
  with no consumer stays out of graph → no buffer → silent 0-byte capture; fix
  adds `ggml_build_forward_expand()`. Hooks: `nemotron-h`, `qwen35`, `qwen2`.
* **BFCL V4 (Mistral5-Nano, 1× MI250X)**: full set mult-turn 54.75 % (1040
  entries, ~7 h 20 m). **Bshort** = deterministic 60-entry ~30 min subset
  (`bfcl_subset_30min.json`, `bfcl_subset30.sh`): plain **66.67 %** (40/60;
  mult-turn 62.5 %).
* **Ladder on BFCL Bshort** (Option-2 proxy, 4 shards): short-RL ckpt (lr=1e-5)
  53.33 % (32/60; long_context 80→0 %). Long-RL ckpt (`max_len=8192`, 20 envs,
  step 300) **63.33 %** (38/60; long_context 0→60 %, miss_func 60→70 %,
  miss_param 40→30 %); mismatch 4.54 %. Still slightly **below plain** overall.
* **RL envs**: 20-env old run (seed 0..19, 168,059 tokens, lr=1e-5): val loss
  0.3999 / acc 0.887 at step 200 (final 0.4144 / 0.838). **100-env TODO4 run**:
  20 original + 80 new scaled variants (`scaled.py`), first 20 reused from
  `$XP/data/rl_envs_long`, 80 captured in 4 shards (seed 20..99); total
  490,712 tokens. RL lr=1e-6, 600 steps, `max_len=8192`, micro-batch 8:
  job 6444508, 1 h 43 m 56 s; val (400 held-out positions) loss 0.8731 →
  0.7935, acc 79.5 % → 84.75 %. Artifacts `$XP/data/rl_envs_100/`
  (`ladder_rl_envs.pt`, 73 MB).
  Proxy `bfcl_ladder_adastra.py`: `/apply-template`+`/tokenize` → slot erase →
  Option-2 decode → parse `[THINK]`/`[TOOL_CALLS]`.
* **Bshort 100-env eval** (job 6450495, 4 shards, 42–61 min each): **63.33 %
  (38/60)** overall; multi-turn 57.5 % (23/40): base 70 %, miss_func 70 %,
  miss_param 30 %, long_context 60 %; irrelevance 75 %. Same overall/category
  profile as the previous 20-env long-RL checkpoint, still 3.33 pp below plain
  Bshort (66.67 %). 470 requests, 2.395 M prompt tokens, 155.7 k generated
  tokens, mismatch 3.58 %, max prompt 25,968 tokens.
* **100-env lr=5e-6, 2x steps** (job 6452663, 1200 steps, reused same rollouts,
  3 h 23 m 33 s, MaxRSS 13.1 GB): eval loss 0.8731 → 0.6349, acc 79.5 % →
  **86.5 %** (best 86.75 % at step 300). At step 600 already 0.7060 / 86.25 %
  vs lr=1e-6 0.7935 / 84.75 %. Artifacts
  `$XP/data/rl_envs_100_lr5e6/`; script `rl_envs_100_train_lr5e6.sh`.
* **Bshort eval lr=5e-6** (job 6454932, 4 shards): **55.0 % (33/60)** worse
  than lr=1e-6 63.33 % / plain 66.67 %: irrelevance 70 % (14/20), multi-turn
  47.5 % (19/40): base 70 %, miss_func 50 %, miss_param 30 %, long_context
  40 %. Mismatch 7.61 % (vs 3.58 % for lr=1e-6), 475 requests, 2.419 M prompt /
  129.0 k gen tokens. Artifacts `$BF/project_ladder_100_lr5e6_subset30/`.
* **32k-context RL, lr=1e-6** (job 6462910, 600 steps, 3300 s, 1 GPU):
  padded-token-budget micro-batches (65536; B=8 at T=8192, B=2-3 long),
  fp16 dense batch arrays, head applied only to the last row (`forward_last`),
  `--max-len 32768` (no truncation; all rollouts <=17 107 tokens so RoPE
  positions are absolute); 10 uniformly spread step checkpoints
  (`ladder_rl_envs_step_XXXX.pt`). Val loss 0.8731 → 0.7925, acc 79.5 → 85.5 %.
  **Bshort eval** (job 6463372, 4 shards, mismatch 3.67 %): **70.0 % (42/60)**
  = +3.33 pp vs plain (66.67 %), first ladder above plain; irrelevance 80.0 %
  (16/20), base 70 %, miss_func 70 %, miss_param 50 %, long_context 70 %.
  461 requests, 2.326 M prompt / 142.5 k gen tokens, max prompt 25 996.
  Artifacts `$XP/data/rl_envs_100_ctx32k_lr1e6/`; results
  `$BF/project_ladder_ctx32k_subset30/`; scripts
  `rl_envs_100_train_ctx32k_lr1e6.sh`, `bfcl_ladder_ctx32k_{shard,combine}.sh`.
* **Full BFCL V4 eval of ctx32k ckpt** (jobs 6465226/6466096/6466216/6466532,
  ~84 GPU-h, wall ~3 h 45 m): 1,040 entries mult-turn + irrelevance:
  irrelevance 82.92 % (199/240), base 64.50 % (129/200), miss_func 59.00 %
  (118/200), miss_param 49.00 % (98/200), long_context 56.00 % (112/200),
  multi-turn **57.12 %** (457/800), all 1,040 **63.08 %** (656/1040) vs plain
  full 61.35 % (638/1040) = **+1.73 pp** (+2.38 pp multi-turn; base +1.5,
  miss_func +5.0, miss_param +3.0, long_context 0, irrelevance -1 entry).
  Results `$BF/project_ladder_ctx32k_full/`; ids `$BF/bfcl_full_{ids,shard_*,repair_*,fix_*}.json`;
  scripts `bfcl_ladder_ctx32k_full_{shard,s6,repair,fix,combine}.sh`. Ops:
  24 shards, node g1344 died -> shard 6 split into 4 (`s6.sh`); killed at
  746/1040 and remaining 294 LPT-split into 60 repair shards (job 6466216)
  using `BB_SHM_DIR` (`/dev/shm` for activs/log, keeps Lustre quota flat);
  11 errors (9 OpenAI SDK 600 s timeout -> BFCL `openai_completion.py` now
  reads `OPENAI_TIMEOUT`, used 7200 s; 2 malformed tool-call args -> proxy
  wraps invalid JSON args) rerun in 11 fix jobs, +6 correct (62.50 -> 63.08 %).
  Mismatch 3.66 %, 9,930 proxy requests, 55.2 M prompt / 2.95 M gen tokens,
  max prompt 67,901.

## 5. TODOs (all on Adastra)

- [x] **TODO1** eval mistral5-nano on BFCL multi_turn + irrelevance — done.
- [x] **TODO2** train ladder on Mistral5-Nano on 10 environments — done.
- [x] **TODO3** eval ladder on BFCL Bshort — done; next: close gap to plain.
- [x] **TODO4** reduce LR to 1E-6 and scale environments to 100, with good
  coverage difficult cases in particular: multi-turns, long context, with missing functions/arguments — done; 100 envs captured (490,712 tokens), lr=1e-6 600 steps (val 0.7935 / 84.75 %), Bshort 63.33 % (38/60), same as previous long-RL ckpt and still below plain 66.67 %. Follow-up lr=5e-6 1200 steps: val loss 0.6349 / acc 86.5 % (job 6452663) but Bshort dropped to 55.0 % (33/60), job 6454932.
- [ ] train with online-GRPO on 32k-context with absolute RoPE: it does increase a lot the compute, but we book a full node (not shared) and exploit all GPUs in parallel

## 6. Gotchas / next steps

`LOGITS_ALL` absent in newer llama.cpp (`n_outputs_max`=`n_batch`; harmless).
`layers2save` comes from cwd; stale `/dev/shm/sem.*`/`ring_buffer_demo` survive
crashes (`xllamacpp.py` cleans sems). Greedy/temp 0 only, exact token-id
prompts, single slot; on cache miss rebuild ladder state. Next: close the
remaining Bshort gap to plain, GPU-side quantized head, larger `max_len`
training. The 30 GB `grp_ccerisara` quota is easily exhausted by capture
`activs.bin` + rollouts; clean intermediates and keep `--array=...%2` for
capture shards. File-count quota (30k) is dominated by the old CPU venv
`~/venvs/bb_cpu` (deleted 2026-12-28) and `~/llama_new` (~9.1k files);
quota now ~9.3k files / 23.8 GB.
