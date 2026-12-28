# Adastra (CALMIP DARI) run of the Option-2 XP — 1 × MI250X, Qwen3.5-9B

Same protocol as the laptop / lully runs (`blackbox/`): inline capture
(`CAPTURE_ACTIVS`, mode A+) → vanilla accuracy → train the 2-layer transformer
ladder on the same data (train = test) → Option-2 prompt-rewrite decode.
Only files here: `run_ladder_adastra.py` (stages) and `xp_1gpu.sh` (Slurm job).

## Cluster facts learned (2026-12-24)

| item                     | value                                                                                                                                                                                                                                   |
| ------------------------ | ---------------------------------------------------------------------                                                                                                                                                                   |
| access                   | only through lully: `~/piadastra/bin/adastra-run '<cmd>'`                                                                                                                                                                               |
| job submission           | `sbatch -A cad18201 -C MI250 …` (never `-p`, never `--qos`)                                                                                                                                                                             |
| strictly **1** GPU       | `-c 8 --threads-per-core=1` (1/8 node ⇒ charged "1 GPUs and 31 GB")                                                                                                                                                                     |
| `--gres=gpu:1` alone     | not enough: SHARED-mode node fraction decides the GPU count (`-c 16` ⇒ 2 GPUs)                                                                                                                                                          |
| `HIP_VISIBLE_DEVICES`    | Slurm does **not** set it; overriding it with a physical id (`4`) makes ROCm invisible and llama.cpp silently falls back to CPU (140 ms/token instead of 18)                                                                            |
| python                   | no torch in any module: `python3 -m venv --system-site-packages` on `anaconda3/2025.12-2` (py3.13, numpy 2.3.5) then `pip install --index-url https://download.pytorch.org/whl/rocm7.0 torch` → `torch 2.10.0+rocm7.0`, works on gfx90a |
| network                  | login nodes have internet **only** with `http(s)_proxy=http://proxy-l-adastra.cines.fr:3128` (also needed for pip; `/etc/profile` sets it, `/etc/profile.d/modules.sh` does not)                                                        |
| quota                    | `~` = `/lus/home/PERSO/grp_ccerisara/ccerisara` overflows around ~10 GB: put the 3.8 GB static `.npz`, the 13 GB ROCm venv and pip's cache under the project dir `/lus/home/CT10/cad18201/ccerisara`                                    |
| `llama.cpp`              | already patched + built on the cluster: `~/llama_new` (`GGML_HIP=ON`, rocm-7.2.0, `build/bin/llama-server`), `gguf-py` there is used by `static_weights`                                                                                |
| server flags             | this newer master still accepts `--no-webui`, `--no-warmup`, `--parallel 1`, token-id array prompts                                                                                                                                     |

## Run

```bash
# from lully-side helper, one allocation, strictly one MI250X package
~/piadastra/bin/adastra-run 'sbatch /lus/home/CT10/cad18201/ccerisara/xp/xp_1gpu.sh'
# stages, resumable individually:
$PY run_ladder_adastra.py static|capture|server|plain|train|decode \
    --threads 8 [--device cpu|cuda] [--tag _1gpu] [--ckpt PATH]
```

`xp_1gpu.sh` exports `BB_TESTDIR` (artifacts) and `TMPDIR` (so the server run
dirs and their `server.log` survive the job).

## Results (job 6406726, node g1344, 1 MI250X, 8 physical cores, f16 KV, ctx 2048, greedy)

Same 6 sentences / 54 next-token positions as the lully run.

| stage                                            | value                          |
| ------------------------------------------------ | ------------------------------ |
| static weight extraction (3.8 GB npz)            | 39.4 s                         |
| server startup (`-ngl 999`)                      | 8.0 s                          |
| vanilla accuracy, static head on captured rows   | 61.11 % (33/54), logloss 2.238 |
| vanilla accuracy, actual server greedy           | 59.26 % (32/54)                |
| Python-head vs server argmax agreement           | 53/54 (one near-tie flip)      |
| ladder (22.03 M params) trained on D, 140 epochs | 15.3 s on GPU (0.109 s/step)   |
| ladder accuracy on the same data                 | 100 % (54/54), logloss 0.0026  |
| Option 2 accuracy (prompt-rewrite decode)        | 100 % (54/54), 22 mismatches repaired |
| prefix cache at every generated step             | `prompt_n == 1`                |

Per-token cost (54 tokens, median / mean over steps):

| variant                          | total  | server HTTP | capture read | ladder | head matmul |
| -------------------------------- | ------ | ----------- | ------------ | ------ | ----------- |
| plain backbone loop (no ladder)  | 18.13 ms | 17.5 ms    | —            | —      | —           |
| Option 2, ladder+head on CPU     | 150.8 ms | 18.7 ms    | 0.30 ms      | 5.7 ms | 118.0 ms    |
| Option 2, ladder+head on MI250X  | 27.4 ms  | 17.8 ms    | 0.25 ms      | 4.0 ms | 5.4 ms      |

Mean per step for the GPU variant: 43.9 ms (the extra is first-step GPU init +
uploading the 4 GB fp32 head and the per-prompt prefill); total wall 3.82 s for
54 generated tokens vs 0.98 s for the plain loop.

So on one MI250X the backbone decode is ~16× faster than the 16-core CPU
(lully: 294 → 18.1 ms/token) and the whole Option-2 overhead collapses to
≈ 10 ms/token once the ladder and the frozen head run on the same GPU —
the full-vocab head (248 320 × 4096) is what makes the CPU-python variant
1.5× slower than the backbone.

---

# Second XP: NemoChonk-Nano-95B-A7B (MoE) on 1 × MI250X

Same protocol, different backbone: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`,
`UD-Q4_K_XL` variant. Files: `xp_nemo_static.sh` (head/embeddings extraction),
`xp_nemo_build.sh` (patch + rebuild of `llama_new`), `xp_nemo_dbg.sh` +
`dbg_capture.py` (capture smoke test), `xp_nemo_xp.sh` (the XP itself).

## Model facts (read out of the GGUF header with `gguf_peek.py` before downloading)

| item          | value                                                                       |
| ------------- | --------------------------------------------------------------------------- |
| architecture  | `nemochonk` (40 blocks, 16 heads, MoE 512 experts / 10 active + 1 shared)   |
| n_embd        | 3072                                                                        |
| n_vocab       | 262 144 (`token_embd` and `output` both **Q8_0**, untied)                   |
| context       | 1 048 576 native (the XP runs `-c 2048`)                                    |
| eos / bos     | 2 / 1                                                                       |
| files         | split GGUF, 2 parts: 49 524 185 280 + 3 858 659 584 B = 53.4 GB             |

`l_out-19` for this arch is not a plain block output: `nemochonk.cpp` collapses
the hyper-connection streams with `hc_head_read` (no `output_norm`), which is
the semantic equivalent of a residual block row; `result_norm` is the same
collapse **with** `output_norm`. Both are full-ubatch rows.

## What the size forced us to change

* **Download**: compute nodes have no route to the internet (the proxy is
  login-node only). `sbatch` download jobs therefore fail; run it with `nohup`
  on the login node instead — 53.4 GB in 3 min 19 s (~270 MB/s) to
  `/lus/home/CT10/cad18201/ccerisara/ggufs/`.
* **`static_weights.py`**: split GGUFs (`_split_part_paths` / `_find_tensor`,
  gguf-py has no split support — each part is a valid GGUF holding the shared
  metadata and only its own tensors) and 4-D tensor shapes
  (`token_embd` is stored as `3072 × 262144 × 1 × 1`).
* **Slurm memory trap**: asking for more memory inflates the SHARED-mode node
  share and therefore the **GPU** count: `--mem=100G` was charged
  "4 GPUs and 123 GB". Keep `--mem=30G` (the default of the 1-GPU share) for GPU
  jobs — the Python peak RSS of the whole pipeline is ~15.3 GB. Big-memory,
  GPU-free stages (weight extraction) go to GENOA with `--mem=120G` (charged
  32 CPUs, 0 GPU).
* **Model load dominates**: 53 GB from Lustre cold ⇒ server startup
  **477–504 s** (the 9B took 8 s). `run_ladder_adastra.py` therefore has a
  composite `xp` stage: one `InlineServer` serves capture + server-vs-static +
  plain baseline + decode, and training runs while that server idles. Per-stage
  servers would have cost 8 min each.

## Capture bug found and fixed (`nemochonk_capture.patch`)

Symptom (`CAPTURE_PROF=1`): the hook fires but nothing is written —

```
capture_ubatch: n=4 tl=3072x4 tn=3072x4
capture: tensor has no backend - skipping ubatch
```

`activs.bin` stayed 0 bytes. Root cause: in `nemochonk.cpp` **neither** capture
tensor is consumed by another op — `cap` (the collapsed `l_out-19`) has no
consumer, and the full-row trunk output is cropped (`crop_before_nextn`) before
`output.weight`. The graph builder only keeps nodes reachable from expanded
outputs, so both tensors are absent from `gf->nodes`, the scheduler never
allocates a buffer for them, and
`ggml_backend_sched_get_tensor_backend()` returns `NULL`. `llm_graph_result::
set_outputs()` does `ggml_set_output()` on them, but marking a tensor that was
never expanded into the graph has no effect on allocation.

Fix (2 lines per hook): `ggml_set_output()` **plus**
`ggml_build_forward_expand()`. For `qwen35`/`nemotron-h`/`qwen2` the bug is
latent only: there the capture tensors do have real consumers (they feed the
next layer / the crop), so they are allocated anyway.

Rebuild on the cluster (no internet on compute nodes; `cmake` is not in any
module):

```bash
module load rocm/7.2.0
pip install cmake            # on the login node (proxy) → venv/bin/cmake, 4.5.1
export PATH=$VENV/bin:/opt/rocm-7.2.0/bin:$PATH CMAKE_POLICY_VERSION_MINIMUM=3.5
cd $BASE/llama_new/build && cmake --build . --target llama-server -j 8   # 6.8 s
```

## Results (job 6407385, node g1343, 1 MI250X, 8 physical cores, `-ngl 999`, f16 KV, ctx 2048, greedy)

Same 6 sentences as the other runs ⇒ 45 next-token positions (they tokenize
shorter with this tokenizer).

| stage                                            | value                                |
| ------------------------------------------------ | ------------------------------------ |
| static weight extraction (3.22 GB npz)           | 99 s (GENOA, peak RSS 15.3 GB)       |
| server startup, 53 GB, `-ngl 999`                | 476.9 s                              |
| capture of 6 prompts (45 rows, 1.16 MB)          | mean HTTP 144 ms, capture read 1.0 ms |
| vanilla accuracy, static head on captured rows   | 40.00 % (18/45), logloss 3.012, margin 1.42 |
| vanilla accuracy, actual server greedy           | 40.00 % (18/45)                      |
| Python-head vs server argmax agreement           | 45/45 (100 %, no near-tie flip)      |
| ladder (22.03 M params) trained on D, 140 epochs | 13.1 s on GPU (0.093 s/step)         |
| ladder accuracy on the same data                 | 100 % (45/45), logloss 0.0701, margin 4.55 |
| Option 2 accuracy (prompt-rewrite decode)        | 100 % (45/45), 27 mismatches repaired |
| prefix cache at every generated step             | `prompt_n == 1`                      |

Per-token cost (45 tokens, median over steps):

| variant                          | total   | server HTTP | capture read | ladder | head matmul |
| -------------------------------- | ------- | ----------- | ------------ | ------ | ----------- |
| plain backbone loop (no ladder)  | 24.3 ms | 24.3 ms     | —            | —      | —           |
| Option 2, ladder+head on MI250X  | 32.2 ms | 24.3 ms     | 0.24 ms      | 4.0 ms | 3.9 ms      |
| Option 2, ladder+head on CPU     | 160.3 ms | 57.3 ms    | 0.29 ms      | 5.5 ms | 97.7 ms     |

(The mean of the GPU variant, 45.3 ms/token, carries the one-off 486 ms of
uploading the 3.2 GB fp32 head to the GPU at the first step; job 6407457 did
the CPU variant with the same checkpoint: accuracy identical, 100 % (45/45),
but the multithreaded NumPy head also slows the *server* down — HTTP 24 →
57 ms — because both compete for the 8 cores.)

## Two models, one GPU — what changed

| measure                     | Qwen3.5-9B dense (Q4_K_M) | NemoChonk-95B-A7B MoE (UD-Q4_K_XL) |
| --------------------------- | ------------------------- | ---------------------------------- |
| backbone decode             | 18.1 ms/token             | 24.3 ms/token                      |
| Option 2 (GPU head+ladder)  | 27.4 ms/token             | 32.2 ms/token                      |
| head matmul                 | 5.4 ms (248 320 × 4096)   | 3.9 ms (262 144 × 3072)            |
| ladder forward              | 4.0 ms                    | 4.0 ms                             |
| capture read                | 0.25 ms                   | 0.24 ms                            |
| Option-2 overhead           | ≈ 9 ms/token              | ≈ 8 ms/token                       |
| Option 2 with head on CPU   | 150.8 ms/token            | 160.3 ms/token                     |
| static extraction           | 39 s / 4.07 GB            | 99 s / 3.22 GB                     |
| server startup              | 8 s                       | 477 s                              |
| vanilla accuracy            | 61.1 %                    | 40.0 %                             |
| head-vs-server agreement    | 53/54 (Q6_K head)         | 45/45 (Q8_0 head)                  |
| ladder accuracy (train=test)| 100 %                     | 100 %                              |

A 95 B MoE (8 B active) costs only ~35 % more per token than the 9 B dense on
the same single MI250X package, and the Option-2 loop is unchanged in
structure: one backbone forward per accepted token, no wasted forward on the
rejected one. The head agreement is exact here because both `token_embd` and
`output` are Q8_0 (the 9B's `output` is Q6_K, which is what flipped the one
near-tie there).

---

# BFCL V4 evaluation: Mistral5-Nano / NemoChonk-95B-A7B

Official BFCL V4 (`bfcl generate` + `bfcl evaluate`) against the local
`llama-server --jinja` native tool-calling endpoint. Model config
`mistral5-nano-FC` (`OpenAICompletionsHandler` subclass that strips
`reasoning_content` from chat history); runner `bfcl_eval_adastra.py`,
Slurm job `bfcl_eval.sh`.

## Full run (1 × MI250X)

- Categories: `irrelevance` (240) + `multi_turn_base` (200),
  `multi_turn_miss_func` (200), `multi_turn_miss_param` (200),
  `multi_turn_long_context` (200) = 1,040 entries.
- Server: 4 parallel slots × 32,768 ctx (`--ctx 131072 --parallel 4`),
  f16 KV, greedy, `-n 2048`.
- Main job `6422353`: **6 h 46 m 03 s** wall (including 7 m 55 s model load;
  800 multi-turn entries generated in 6 h 37 m 09 s, then scored).
- Long-context repair job `6427850`: **33 m 52 s** wall (including 8 m 05 s
  model load), re-ran the 13 `multi_turn_long_context` entries whose requests
  exceeded 32,768 tokens (up to ~88k tokens) with 1 slot × 131,072 ctx.
- Total wall time for the complete evaluation: **≈ 7 h 20 m** on 1× MI250X.

## Scores

| category                  | full-set acc. | Bshort acc. | Bshort correct |
| ------------------------- | ------------: | ----------: | -------------: |
| `irrelevance`             |       83.33 % |      75.0 % |          15/20 |
| `multi_turn_base`         |       63.00 % |      70.0 % |           7/10 |
| `multi_turn_miss_func`    |       54.00 % |      60.0 % |           6/10 |
| `multi_turn_miss_param`   |       46.00 % |      40.0 % |           4/10 |
| `multi_turn_long_context` |       56.00 % |      80.0 % |           8/10 |
| **Multi-turn overall**    |   **54.75 %** |  **62.5 %** |      **25/40** |
| **All Bshort entries**    |             — | **66.67 %** |      **40/60** |

`Bshort` is the deterministic 60-entry ~30-minute subset defined in
`AGENTS.md` and `bfcl_subset_30min.json`. Its scores above were extracted from
the existing full-run `*_score.json` failure logs **without re-running the
model** (each score file's line 1 is the accuracy summary; each following line
is one failed entry).

Bshort wrong IDs:

- `irrelevance`: `115`, `160`, `228`, `43`, `65`
- `multi_turn_base`: `194`, `51`, `62`
- `multi_turn_miss_func`: `179`, `196`, `49`, `88`
- `multi_turn_miss_param`: `115`, `147`, `178`, `62`, `73`, `75`
- `multi_turn_long_context`: `79`, `84`

---

# Ladder Option-2 BFCL Bshort eval (job `6440851`, 4 x 1 MI250X shards)

Checkpoint: `xp/data/rl_envs/ladder_rl_envs_lr1em05.pt` (RL lr=1e-5).
Runner: `bfcl_ladder_adastra.py` (OpenAI-compatible proxy: `/apply-template` +
`/tokenize` → slot erase → Option-2 capture/rewrite decode → parse
`[THINK]`/`[TOOL_CALLS]`), 4 shard jobs, then combined BFCL `evaluate`.

| category                  | plain Bshort | ladder Bshort | delta |
| ------------------------- | -----------: | ------------: | ----: |
| `irrelevance`             |      75.0 % (15/20) | **80.0 % (16/20)** | +5.0 pp |
| `multi_turn_base`         |      70.0 % (7/10)  | 70.0 % (7/10)  | 0 |
| `multi_turn_miss_func`    |      60.0 % (6/10)  | 50.0 % (5/10)  | -10.0 pp |
| `multi_turn_miss_param`   |      40.0 % (4/10)  | 40.0 % (4/10)  | 0 |
| `multi_turn_long_context` |      80.0 % (8/10)  | **0.0 % (0/10)** | -80.0 pp |
| **Multi-turn overall**    | **62.5 % (25/40)** | **40.0 % (16/40)** | -22.5 pp |
| **All 60 Bshort entries** | **66.67 % (40/60)** | **53.33 % (32/60)** | -13.33 pp |

402 proxy requests, 1.65 M prompt tokens, 136.7 k generated tokens; 397/402
stopped on EOS (5 hit `max_new_tokens`). Results: `project_ladder_subset30/`.

---

# Ladder Option-2 BFCL Bshort eval, long-context RL checkpoint (job `6443068`)

Checkpoint: `xp/data/rl_envs_long/ladder_rl_envs.pt` (20-env RL with
`max_len=8192`, final step 300; best val was step 200 but only the final
checkpoint was saved). 4 x 1 MI250X shards (`bfcl_ladder_long_shard.sh`),
merged with `bfcl_ladder_long_combine.sh`.

| category                  | plain Bshort | ladder (short RL) | ladder (long RL) | delta vs plain |
| ------------------------- | -----------: | ----------------: | ---------------: | -------------: |
| `irrelevance`             | 75.0 % (15/20) | 80.0 % (16/20) | 75.0 % (15/20) | 0 |
| `multi_turn_base`         | 70.0 % (7/10)  | 70.0 % (7/10)  | 70.0 % (7/10)  | 0 |
| `multi_turn_miss_func`    | 60.0 % (6/10)  | 50.0 % (5/10)  | **70.0 % (7/10)** | +10.0 pp |
| `multi_turn_miss_param`   | 40.0 % (4/10)  | 40.0 % (4/10)  | 30.0 % (3/10)  | -10.0 pp |
| `multi_turn_long_context` | 80.0 % (8/10)  | 0.0 % (0/10)   | **60.0 % (6/10)** | -20.0 pp |
| **Multi-turn overall**    | **62.5 % (25/40)** | **40.0 % (16/40)** | **57.5 % (23/40)** | -5.0 pp |
| **All 60 Bshort entries** | **66.67 % (40/60)** | **53.33 % (32/60)** | **63.33 % (38/60)** | -3.33 pp |

471 proxy requests, 2.40 M prompt tokens, 162.7 k generated tokens; 463/471
stopped on EOS (8 hit `max_new_tokens`); max prompt 25,993 tokens, mismatch
rate 4.54%. Long-context category recovered 0% -> 60% after raising
`max_len` to 8192 and adding the 10 very-long-context environments. Results:
`project_ladder_long_subset30/`; shards: `project_ladder_long_shard{0..3}/`.

---

# TODO4: 100-env RL (lr=1e-6) and BFCL Bshort eval (jobs 6444296 / 6444508 / 6450495)

`blackbox/environments/scaled.py` adds 20 new workflow domains × 4 variants
(`long`, `miss_param`, `miss_func`, `hard`) = 80 new environments; registry now
has **100** (20 original + 80 scaled). Coverage tags: `multi_turn_base` 100,
`long_context` 99, `miss_param` 46, `miss_func` 45, `irrelevance` 1; 39
very-long-context cases (≥30k chars) across seeds 0/1/7.
`python3 -m blackbox.environments selftest` → 100 envs × 3 seeds OK.

## Capture (jobs `6444296_0..3`)

The first 20 environments (seeds 0..19) were already captured in
`$XP/data/rl_envs_long`; the 80 new scaled environments were captured in 4
parallel shards of 20 (seeds 20..39, …, 80..99; `--array=0-3%2`; 6 m 25 s–7 m
04 s per shard). `merge_rl_envs_100.py` merged the 4 rollouts + original 20 into
`$XP/data/rl_envs_100/rl_envs_rollouts.pkl` (5.7 GB, 100 envs, **490,712
tokens**, 100 episodes) and removed the part dirs.

Operational fixes required by the 30 GB Lustre **group quota**
(`grp_ccerisara`: soft 29 GB / hard 30 GB; check `lfs quota -g grp_ccerisara
/lus/home`): `$XP/data` is group-owned `grp_ccerisara`, and `activs.bin` is
~24 KB per prompt token, so capture now (a) loads token-only static weights,
(b) spills each rollout and (c) deletes `server_run/activs.bin` immediately
after stopping the server. Earlier full-100 capture attempts failed with
`Errno 122 Disk quota exceeded`; two concurrent parts keep peak usage safely
under the limit.

## RL training (job `6444508`, 1 h 43 m 56 s = 6205 s)

`rl_envs_adastra.py train --steps 600 --lr 1e-6 --max-len 8192
--positions-per-env 1 --group-size 4 --top-m 16 --temperature 1.5
--eval-every 100 --eval-max 4 --micro-batch 8 --device cuda`.
Training chunks length-sorted micro-batches (`_make_padded_batch`), so short
environments are not padded to `max_len=8192` because of long-context envs.
Checkpoint: `$XP/data/rl_envs_100/ladder_rl_envs.pt` (73 MB).

| step | eval loss | eval acc (400 positions) |
| ---: | --------: | -----------------------: |
| 0    | 0.8731    | 79.50 %                  |
| 100  | 0.8568    | 81.25 %                  |
| 200  | 0.8419    | 82.25 %                  |
| 300  | 0.8311    | 83.50 %                  |
| 400  | 0.8165    | 84.25 %                  |
| 500  | 0.8036    | 84.00 %                  |
| 600  | 0.7935    | 84.75 %                  |

## Bshort evaluation (job `6450495`, 4 shards, 42–61 min each)

`bfcl_ladder_100_shard.sh` + `bfcl_ladder_100_combine.sh`, checkpoint
`rl_envs_100/ladder_rl_envs.pt`. 470 proxy requests, 2.395 M prompt tokens,
155.7 k generated tokens, 461/470 stopped on EOS (9 hit `max_new_tokens`),
mismatch rate 3.58 %, max prompt 25,968 tokens. Results:
`project_ladder_100_subset30/`; shards: `project_ladder_100_shard{0..3}/`.

| category                  | plain Bshort        | ladder (short RL)   | ladder (long RL)    | ladder (100 env, lr=1e-6) | delta vs plain |
| ------------------------- | ------------------- | ------------------- | ------------------- | ------------------------- | -------------- |
| `irrelevance`             | 75.0 % (15/20)      | 80.0 % (16/20)      | 75.0 % (15/20)      | 75.0 % (15/20)            | 0              |
| `multi_turn_base`         | 70.0 % (7/10)       | 70.0 % (7/10)       | 70.0 % (7/10)       | 70.0 % (7/10)             | 0              |
| `multi_turn_miss_func`    | 60.0 % (6/10)       | 50.0 % (5/10)       | 70.0 % (7/10)       | 70.0 % (7/10)             | +10.0 pp       |
| `multi_turn_miss_param`   | 40.0 % (4/10)       | 40.0 % (4/10)       | 30.0 % (3/10)       | 30.0 % (3/10)             | -10.0 pp       |
| `multi_turn_long_context` | 80.0 % (8/10)       | 0.0 % (0/10)        | 60.0 % (6/10)       | 60.0 % (6/10)             | -20.0 pp       |
| **Multi-turn overall**    | **62.5 % (25/40)**  | **40.0 % (16/40)**  | **57.5 % (23/40)**  | **57.5 % (23/40)**        | -5.0 pp        |
| **All 60 Bshort entries** | **66.67 % (40/60)** | **53.33 % (32/60)** | **63.33 % (38/60)** | **63.33 % (38/60)**       | -3.33 pp       |

The 100-env lr=1e-6 recipe matches the 20-env long-RL checkpoint exactly on
Bshort (same overall and per-category accuracies) and remains slightly below
plain. The main remaining gap is `multi_turn_miss_param` (30% vs plain 40%) and
long-context (60% vs plain 80%).

## Follow-up: lr=5e-6, 1200 steps (job `6452663`, 3 h 23 m 33 s)

Reused the same 100-env captured rollouts (`rl_envs_100/rl_envs_rollouts.pkl`,
symlinked into `rl_envs_100_lr5e6/`); only RL optimization rerun with
`--steps 1200 --lr 5e-6`, all other hyperparameters unchanged. MaxRSS 13.1 GB;
checkpoint `$XP/data/rl_envs_100_lr5e6/ladder_rl_envs.pt`.

| step | lr=1e-6 loss | lr=1e-6 acc | lr=5e-6 loss | lr=5e-6 acc |
| ---: | -----------: | ----------: | -----------: | ----------: |
| 0    | 0.8731       | 79.50 %     | 0.8731       | 79.50 %     |
| 100  | 0.8568       | 81.25 %     | 0.8086       | 84.75 %     |
| 200  | 0.8419       | 82.25 %     | 0.7683       | 86.25 %     |
| 300  | 0.8311       | 83.50 %     | 0.7517       | 86.75 %     |
| 400  | 0.8165       | 84.25 %     | 0.7216       | 86.25 %     |
| 500  | 0.8036       | 84.00 %     | 0.7095       | 86.25 %     |
| 600  | 0.7935       | 84.75 %     | 0.7060       | 86.25 %     |
| 700  | —            | —           | 0.6781       | 86.25 %     |
| 800  | —            | —           | 0.6720       | 86.25 %     |
| 900  | —            | —           | 0.6496       | 86.25 %     |
| 1000 | —            | —           | 0.6501       | 86.50 %     |
| 1100 | —            | —           | 0.6321       | 86.00 %     |
| 1200 | —            | —           | 0.6349       | 86.50 %     |

lr=5e-6 reaches in 100 steps the accuracy the lr=1e-6 run only reached near
step 600, and final loss keeps dropping (0.6349 vs 0.7935) while validation
accuracy plateaus around 86–87 %. No BFCL evaluation has been run for this
checkpoint yet.

## Bshort eval for lr=5e-6 checkpoint (job `6454932`, 4 shards)

Checkpoint `rl_envs_100_lr5e6/ladder_rl_envs.pt`; scripts
`bfcl_ladder_100_lr5e6_shard.sh` + `bfcl_ladder_100_lr5e6_combine.sh`; results
`$BF/project_ladder_100_lr5e6_subset30/`. 475 requests, 2.419 M prompt tokens,
129.0 k generated tokens, mismatch **7.61 %** (vs 3.58 % for lr=1e-6), max
prompt 25,925 tokens.

| category                  | lr=1e-6 (100 env)  | lr=5e-6 (1200 st) |
| ------------------------- | -----------------: | -----------------: |
| `irrelevance`             | 75.0 % (15/20)     | 70.0 % (14/20)     |
| `multi_turn_base`         | 70.0 % (7/10)      | 70.0 % (7/10)      |
| `multi_turn_miss_func`    | 70.0 % (7/10)      | 50.0 % (5/10)      |
| `multi_turn_miss_param`   | 30.0 % (3/10)      | 30.0 % (3/10)      |
| `multi_turn_long_context` | 60.0 % (6/10)      | 40.0 % (4/10)      |
| **Multi-turn overall**    | **57.5 % (23/40)** | **47.5 % (19/40)** |
| **All 60 Bshort entries** | **63.33 % (38/60)**| **55.0 % (33/60)** |

Despite much better validation gold-token accuracy (86.5 % vs 84.75 %), the
lr=5e-6 / 1200-step checkpoint is worse on BFCL Bshort (55.0 % vs 63.33 %,
and below plain 66.67 %), with a doubled proxy mismatch rate. Validation
over-optimization of the offline bandit does not translate to better closed-loop
decoding.

## 32k-context RL (job `6462910`, lr=1e-6, 600 steps)

Same 100-env captured rollouts as TODO4, but the training loop drops the
8 192-row truncation and uses the 32k captured context. `rl_envs_100_train_ctx32k_lr1e6.sh`
runs with `--max-len 32768 --max-tokens-per-batch 65536 --save-every 0 --n-saves 10`
(outputs in `$XP/data/rl_envs_100_ctx32k_lr1e6/`). Code changes
(`blackbox/rl_environments.py`, `blackbox/ladder_model.py`):

* padded-token-budget batching (`_chunk_entries_by_tokens`) instead of a fixed
  micro-batch count: B=8 at T=8192 (same envelope), B=2 at T=32768 -> full
  32k context fits on 1 MI250X (no multi-GPU needed);
* dense batch arrays kept fp16 (rollouts are already fp16; lossless) and
  upcast inside the ladder forward, freeing the inflated batch before backward;
* frozen head applied only to the last (state) row (`forward_last` in
  `TransformerLadderTorch.forward_last`), avoiding the
  `(B, T, n_embd)` bias tensor and its T x d_model x n_embd matmul;
* 10 uniformly spread step checkpoints (`--n-saves 10` -> steps
  60..600, `ladder_rl_envs_step_XXXX.pt`).

Verified with `smoke_ctx_bandit.py` on CPU (forward_last == full-forward last
rows exactly, gradients identical, chunk budget respected, step saves written).

| step | 8192 run loss | 8192 run acc | 32k run loss | 32k run acc |
| ---: | ------------: | -----------: | -----------: | ----------: |
| 0    | 0.8731        | 79.50 %      | 0.8731       | 79.50 %     |
| 100  | 0.8568        | 81.25 %      | 0.8602       | 80.50 %     |
| 200  | 0.8419        | 82.25 %      | 0.8499       | 82.25 %     |
| 300  | 0.8311        | 83.50 %      | 0.8365       | 83.00 %     |
| 400  | 0.8165        | 84.25 %      | 0.8184       | 84.00 %     |
| 500  | 0.8036        | 84.00 %      | 0.8051       | 84.30 %     |
| 600  | 0.7935        | 84.75 %      | 0.7925       | 85.50 %     |

Wall time 3300 s (~48 min faster than the 8192 run's 6205 s, thanks to the head slicing and fp16 batches offsetting the longer windows). Checkpoint
`ladder_rl_envs.pt` plus 10 step checkpoints (~73 MB each); only the final
(step 600) checkpoint has been BFCL-evaluated (Bshort + full set below).

## Bshort eval of the 32k-context checkpoint (jobs `6463372_0..3`)

Checkpoint `$XP/data/rl_envs_100_ctx32k_lr1e6/ladder_rl_envs.pt` (final, step
600), scripts `bfcl_ladder_ctx32k_shard.sh` + `bfcl_ladder_ctx32k_combine.sh`,
results `$BF/project_ladder_ctx32k_subset30/`. 461 proxy requests, 2 325 768
prompt tokens, 142 506 generated tokens, 456 stopped on EOS (5 hit
`max_new_tokens`), mismatch 5 241/142 962 = 3.67 %, max prompt 25 996 tokens.

| category                  | plain Bshort        | 100 env lr=1e-6     | 32k ctx lr=1e-6 (step 600) | delta vs plain |
| ------------------------- | ------------------- | ------------------- | -------------------------- | -------------- |
| `irrelevance`             | 75.0 % (15/20)      | 75.0 % (15/20)      | 80.0 % (16/20)             | +5.0 pp        |
| `multi_turn_base`         | 70.0 % (7/10)       | 70.0 % (7/10)       | 70.0 % (7/10)              | 0              |
| `multi_turn_miss_func`    | 60.0 % (6/10)       | 70.0 % (7/10)       | 70.0 % (7/10)              | +10.0 pp       |
| `multi_turn_miss_param`   | 40.0 % (4/10)       | 30.0 % (3/10)       | 50.0 % (5/10)              | +10.0 pp       |
| `multi_turn_long_context` | 80.0 % (8/10)       | 60.0 % (6/10)       | 70.0 % (7/10)              | -10.0 pp       |
| **Multi-turn overall**    | **62.5 % (25/40)**  | **57.5 % (23/40)**  | **65.0 % (26/40)**         | **+2.5 pp**    |
| **All 60 Bshort entries** | **66.67 % (40/60)** | **63.33 % (38/60)** | **70.0 % (42/60)**         | **+3.33 pp**   |

First ladder checkpoint above the plain backbone on Bshort (+3.33 pp), with
gains in `miss_param`, `miss_func` and `irrelevance`; `long_context` improved
60 -> 70 % but remains 10 pp below plain.

## Full BFCL V4 eval of the 32k-context checkpoint (jobs `6465226`, `6466096`, `6466216`, `6466532`)

Checkpoint `$XP/data/rl_envs_100_ctx32k_lr1e6/ladder_rl_envs.pt` (final, step
600), same `bfcl_ladder_adastra.py` proxy (1× MI250X per shard, `--ctx 131072
--parallel 1 --ngl 999 --threads 8`, greedy, `-n 2048`), categories
`irrelevance,multi_turn` = **1,040 entries** (240 + 4 × 200). Full test ids
`$BF/bfcl_full_ids.json`; merged results/score in `$BF/project_ladder_ctx32k_full/`.

| category                  | plain full run        | 32k ctx ladder (step 600) | delta      |
| ------------------------- | --------------------: | ------------------------: | ---------: |
| `irrelevance`             | 83.33 % (200/240)     | 82.92 % (199/240)         | -0.42 pp   |
| `multi_turn_base`         | 63.00 % (126/200)     | 64.50 % (129/200)         | +1.50 pp   |
| `multi_turn_miss_func`    | 54.00 % (108/200)     | 59.00 % (118/200)         | +5.00 pp   |
| `multi_turn_miss_param`   | 46.00 % (92/200)      | 49.00 % (98/200)          | +3.00 pp   |
| `multi_turn_long_context` | 56.00 % (112/200)     | 56.00 % (112/200)         | 0          |
| **Multi-turn overall**    | **54.75 % (438/800)** | **57.12 % (457/800)**     | **+2.38 pp** |
| **All 1,040 entries**     | **61.35 % (638/1040)**| **63.08 % (656/1040)**    | **+1.73 pp** |

First ladder checkpoint above the plain backbone on the full BFCL V4
multi-turn + irrelevance set (+1.73 pp overall; +2.38 pp multi-turn, gains on
`miss_func`, `miss_param`, `base`, tie on `long_context`, one fewer
`irrelevance`).

### Execution / ops notes

- 24 LPT-balanced shards (`bfcl_full_shard_{0..23}.json`, weighted by plain
  per-entry latency; `bfcl_ladder_ctx32k_full_shard.sh`, array 0-23). Node
  `g1344` died at ~16:13 (Slurm requeued task 6 on `g1345`, restarting from
  scratch); canceled it and split shard 6 into 4 sub-shards
  (`bfcl_full_shard_6{a..d}.json`, `bfcl_ladder_ctx32k_full_s6.sh`, job
  `6466096`).
- Run canceled at 746/1,040 completed entries; the remaining 294 entries were
  LPT-split into 60 repair shards (`bfcl_full_repair_{0..59}.json`,
  `bfcl_ladder_ctx32k_full_repair.sh`, job `6466216`, 60× 1 GPU, 38 min wall).
  New proxy env `BB_SHM_DIR` puts `activs.bin` / `server.log` in `/dev/shm`
  (tmpfs) to avoid growing the `/lus/home` quota during capture; large
  `activs.bin`/`server.log` of finished shard dirs were also deleted.
- 11 entries initially ended as `Error during inference`: 9
  `multi_turn_long_context` hit the OpenAI SDK default 600 s client timeout on
  slow long-context generations; 2 hit HTTP 500 in `/apply-template` when a
  truncated model tool-call had invalid JSON arguments. Fixed both: BFCL
  `$BF/gorilla/berkeley-function-call-leaderboard/bfcl_eval/model_handler/
  api_inference/openai_completion.py` now honours `OPENAI_TIMEOUT` (used
  7200 s) and the proxy wraps invalid tool-call arguments in valid JSON
  before returning them.
  The 11 entries were re-run in 11 single-entry jobs
  (`bfcl_full_fix_{0..10}.json`, `bfcl_ladder_ctx32k_full_fix.sh`, job
  `6466532`); 6/11 became correct (`long_context` +5, `miss_func` +1), lifting
  the merged full-set score from 62.50 % to 63.08 %.
- Merged with `bfcl_ladder_ctx32k_full_combine.sh` (combines main shards,
  `6a..6d`, repair and fix dirs; latest dir wins per id; checks 0 missing in
  each category). Final trace totals (incl. abandoned/retried requests):
  9 930 proxy requests, 55.2 M prompt tokens, 2.95 M generated tokens,
  mismatch 108 588 / 2 963 846 = 3.66 %, max prompt 67 901 tokens.
- Charged GPU time: 52.0 + 1.6 + 27.2 + 3.3 = **84.1 GPU-h** across the 4 job
  arrays (~3 h 45 min wall-end-to-end); budget allocation is 14,000 GPU-h.

## Quota cleanup (2026-12-28)

File-count quota had gone over soft (31 417 / 30 000). Removed old CPU venv
`~/venvs/bb_cpu` (21 869 files) and `~/.cache` (compiler/pip cache), obsolete
Qwen3.5-9B artifacts (`qwen35-9b.static.npz` 4.07 GB, `ladder9b*.pt`),
duplicate rollouts in `rl_envs_long` (2.0 GB) and `rl_envs` (356 MB), tmp/
server scratch dirs, old job logs/traces/test files, and unused sweep ladders.
Kept: `nemo95b.static.npz`, `rl_envs_100/rl_envs_rollouts.pkl` (5.7 GB dataset,
symlinked by later runs), final checkpoints + metrics/summaries of each run,
the 10 ctx32k step checkpoints, and the early-XP result JSONs. Quota now
9 276 / 30 000 files.
