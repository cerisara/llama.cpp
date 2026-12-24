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
