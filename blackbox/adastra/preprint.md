TODO:
- "The complete final training recipe costs about 2 GPU-h on a single GPU": it
  could run entirely on a 32GB GPU, right?
- synthetic data: show examples of reference trajectories; for long ones, detail
  the main steps (sequence of tool calls, length of each segments...)
- implement an online-GRPO instead of offline REINFORCE
- scale training and environments; add replay?
- choose random subsets of various benchmarks to make fast evals

# Teaching a Frozen 95B MoE to Use Tools with a 19M-Parameter Transformer Ladder: A Low-Resource Feasibility Study on BFCL V4

*Preprint / technical report. Draft based on the experiments documented in
`blackbox/adastra/README.md` (status: 2026-12-28).*

## Abstract

Can a large, quantized, state-of-the-art pretrained language model be improved
on agentic tool-use tasks without fine-tuning the backbone, without a
multi-GPU training cluster, and without changing the deployed model weights?
We study a black-box *transformer ladder*: a small (~19M-parameter, two-layer)
transformer that reads frozen backbone token embeddings together with two
frozen intermediate activations (`l_out-19` and `result_norm`) and emits a
per-position bias added to `result_norm` before the frozen output projection.
The backbone — a 95B-parameter Mixture-of-Experts model (NemoChonk-Nano-95B-A7B,
Q4_K_XL) — remains untouched. We train the ladder with an offline,
contextual-bandit REINFORCE objective on 100 procedurally generated BFCL-style
multi-turn tool-use environments (490,712 tokens, captured once), then evaluate
zero-shot on the official Berkeley Function-Calling Leaderboard V4 (BFCL V4,
1,040 entries) through an OpenAI-compatible proxy. The ladder improves the
backbone from 61.35% to 63.08% overall (+1.73 pp; +18 entries), and from 54.75%
to 57.12% on multi-turn entries (+2.38 pp), with gains concentrated on missing
functions (+5.00 pp) and missing parameters (+3.00 pp). The final training run
took 3,300 s (0.92 GPU-h) on one MI250X GPU; with a one-off activation capture
pass, the complete training recipe costs about 2 GPU-h on a single GPU. A
rank-16 qLoRA adapter on the same backbone is estimated to require one to two
orders of magnitude more training compute (tens of GPU-h), substantially more
memory, and either offloading or multiple GPUs at 32k context. We conclude
that the ladder approach is a practical, low-resource route to positive
agentic transfer from a frozen SOTA model, while also documenting its current
limits: the gain is modest, validation over-optimization can hurt closed-loop
decoding, and long-context behavior remains near parity.

## 1. Objective and motivation

Our goal is to show that a strong pretrained model can be improved on agentic
tasks with **limited resources**:

* the pretrained backbone stays frozen, quantized, and served by an unchanged
  inference engine (`llama-server`);
* the only trainable component is a small side network (the ladder), trained on
  **one GPU** from frozen activations captured once;
* the adapted model is evaluated on a real, unseen agentic benchmark (BFCL V4),
  not just on the synthetic training tasks.

We call the resulting inference protocol **Option 2**: the backbone produces
its normal hidden states, while the ladder rewrites the next-token distribution
in a black-box way. Because the ladder is zero-initialized at its output head,
the adapted model is initially *identical* to the plain backbone and can be
disabled at any time without changing the deployed backbone.

## 2. The transformer ladder, for readers new to the idea

### 2.1 What problem does it solve?

A pretrained decoder-only LLM computes, at every position `t`, a hidden state
`h_t` (the final normalized residual stream, called `result_norm`). A frozen
output projection `W_out` maps `h_t` to vocabulary logits:
`logits_t = h_t W_out^T`. Fine-tuning changes the backbone weights themselves.
The ladder instead learns a correction `b_t` to the hidden state:

```
b_t      = Head( Ladder(x_{<=t}, m_{<=t}, h_{<=t}) )
logits'_t = (h_t + b_t) W_out^T
```

Here `x_t` is the frozen token embedding of token `t` (so the ladder does not
need its own embedding table), `m_t` is an intermediate backbone activation
from block 20 (`l_out-19`), and `h_t` is the final normalized activation
(`result_norm`). The backbone, `W_out`, and the embedding matrix are all
frozen.

### 2.2 Architecture

The ladder is a standard 2-layer Transformer decoder operating in a much
smaller width (`d_model = 512`, 8 attention heads) than the backbone:

1. **Input projection.** Token embeddings `x_t` (dimension `d` = 3072 for
   NemoChonk; 4096 for Qwen3.5-9B) are linearly projected to 512 dimensions
   without bias.
2. **Each of the two layers** contains, in order:
   * **Causal self-attention** over the ladder's own positions (queries, keys,
     values, output all 512-d; RoPE positional encoding; no bias).
   * **Causal cross-attention** in which the queries come from the ladder's
     hidden state and the keys/values come from a frozen backbone stream. Layer
     1 cross-attends to `l_out-19`; layer 2 cross-attends to `result_norm`.
     The cross-attention is causal, so position `t` only sees backbone rows at
     positions `<= t`. Keys/values are projected from backbone width `d` to 512.
   * **SwiGLU MLP** with hidden width 2048 (512 → 2048 → 512).
   * RMSNorm and residual connections around each sub-layer.
3. **Output head.** After a final RMSNorm, a linear layer maps 512 → `d` and
   produces the bias `b_t`. Both weight and bias of this head are initialized
   to **zero**, so at step 0 the ladder has no effect (`b_t = 0`).

The ladder has **18.88M trainable parameters** on the 3072-d NemoChonk backbone
(~22.03M on the 4096-d Qwen3.5-9B backbone used in earlier architectural
gates). For NemoChonk, that is about 0.02% of the 95B backbone parameters and
0.27% of its 7B active parameters per token.

### 2.3 Incremental inference and the one-forward-per-token trick

For decoding, the ladder keeps its own small KV cache (two layers of 512-d
self-attention and cross-attention), exactly like a normal decoder. At each
step only the new token embedding and the corresponding backbone activation
row need to be appended. The Python loop computes

```
y' = argmax( (h_t + b_t) W_out^T )
```

and accepts `y'`. With `cache_prompt=true`, `--parallel 1`, exact token-id
prompts, and `n_predict=1`, the server reports `prompt_n == 1` at every step:
the token sampled by the server is telemetry only and is never decoded into
the KV cache if it differs from `y'`. Hence a mismatch costs **no extra
backbone forward pass**. On the BFCL full run the mismatch rate was 3.66%
(108,588 / 2,963,846 generated tokens).

Measured overhead on one MI250X with the ladder and frozen output head on the
same GPU:

| backbone (quantized)      | plain ms/token | Option-2 ms/token | ladder ms | head ms | capture read ms |
| ------------------------- | -------------: | ----------------: | --------: | ------: | --------------: |
| Qwen3.5-9B Q4_K_M         |           18.1 |              27.4 |       4.0 |     5.4 |            0.25 |
| NemoChonk-95B-A7B Q4_K_XL |           24.3 |              32.2 |       4.0 |     3.9 |            0.24 |

Thus the complete Option-2 overhead is **~8–9 ms/token** (~30–35%) when the
ladder and frozen head run on the same GPU. The frozen output head is large
(262,144 × 3072 fp32 ~ 3.2 GB for NemoChonk), so leaving it on CPU makes the
Python head matmul 98–118 ms/token and is not competitive; placing it on the
GPU with the ladder is the practical configuration.

## 3. Training algorithm: offline contextual-bandit REINFORCE

### 3.1 Why not ordinary backpropagation through the LLM?

The backbone is an opaque quantized GGUF served by `llama-server`. The ladder
only reads frozen activations, so gradients never flow through the 95B model.
This makes training cheap and lets us treat every assistant-token position as
a state in a one-step decision problem.

### 3.2 State, action, reward

For each environment we render one reference episode and run a single
capture pass with the frozen backbone. Every assistant-token position becomes
a training example:

* **State (`s_t`):** a causal window ending at the state position, containing
  the token embeddings `x_{s..t}`, the `l_out-19` rows `m_{s..t}`, and the
  `result_norm` rows `h_{s..t}`. The window is truncated at `max_len` (8,192 in
  the first runs, raised to 32,768 for the final run; all captured rollouts
  fit within 32k, with absolute RoPE positions).
* **Action (`a`):** the next assistant token. Because a full 262k-way softmax
  at every training step is wasteful, the candidate set `C_t` is restricted to
  the current policy's top-M tokens (M = 16), with the reference/gold token
  forced into the set by replacing the lowest-ranked candidate if absent.
* **Policy:** `pi_theta(a | s_t) = softmax(z_a / tau)` over `C_t`, where `z_a` are the
  ladder-biased logits from `(h_t + b_t) W_out^T`, and temperature `tau = 1.5`.
* **Reward:** `r(a) = 1` if the sampled token equals the reference token, else
  `0`. This is a sparse binary reward for matching the reference continuation,
  not a dense environment score.

The state uses the **reference (teacher-forced) trajectory**; this is an
offline contextual-bandit view of the environments, not an online rollout
loop.

### 3.3 Estimator, baseline, and regularizers

We use REINFORCE with an **exact expected baseline**. For each state, let
`p_gold = pi_theta(gold | s_t)` within the restricted candidate set. Because the
reward is binary, `E_{a~pi}[r(a)] = p_gold`, so

```
advantage  A = (r - p_gold) / max(p_gold, 0.02)
```

is unbiased and has zero expected value under the current policy. Dividing by
`max(p_gold, 0.02)` keeps gradients useful when the gold probability is small
or the policy saturates (the floor caps the scale at 50). We draw `K = 4`
samples per state (`group_size = 4`) to reduce variance, but the baseline is
the analytic `p_gold`, not a group mean.

The per-step loss is

```
L = -(1 / (B·K)) sum A · log pi_theta(a | s)  +  lambda_bias ||b||² / d  -  beta H(pi)
```

with `lambda_bias = 1e-4` (bias L2 penalty), `beta = 1e-3` (entropy bonus), Adam
optimizer at fixed learning rate `1e-6`, gradient clipping at norm 1.0, and
one sampled state per environment per step (`B = 100`). Validation uses every
fifth assistant position (capped at 4 per environment, 400 positions total)
and reports gold-token loss/accuracy.

Compared with PPO or GRPO, this design needs no value network, no KL-to-
reference term, and no on-policy backbone generation: the frozen policy's
state distribution is precomputed once, and the only learnable object is the
small bias head. The price is distribution shift: training states always come
from the reference trajectory, whereas BFCL decoding visits states generated
by the ladder itself.

### 3.4 Making 32k-context training fit on one GPU

The final run uses several implementation choices that keep the update within
one MI250X partition:

* **Padded-token-budget batching:** length-sorted micro-batches with a 65,536
  padded-token budget (B = 8 at T = 8,192; B = 2 at T = 32,768), so a full 32k
  state fits without multi-GPU parallelism.
* **fp16 batch storage:** activations are stored in fp16 (lossless w.r.t. the
  captured data) and upcast inside the ladder forward; the inflated batch is
  freed before backward.
* **Head slicing:** `forward_last` applies the frozen output head only to the
  last/state row, avoiding a `(B, T, d)` bias tensor and a `T × d_model × vocab`
  matmul.
* **Exact gradient accumulation:** each chunk's loss is normalized by the full
  (`total_B × K`) batch size.

Peak host RSS of the RL job was 13.1 GB under a 30 GB job limit, with 8
physical cores and one MI250X.

## 4. Data and benchmark

### 4.1 Synthetic training environments

The training corpus consists of **100 procedural BFCL-style environments**,
all deterministic and generated locally (no BFCL data is used for training):

* 20 original environments: 10 short/medium tool-use domains (flight booking,
  hotel reservation, calendar, shopping, email, files, CRM, weather
  irrelevance, support tickets, music playlists) plus 10 very-long-context
  audit domains with tens of thousands of characters of padded decoy records
  (incident logs, contracts, warehouse picks, wiki lookups, fraud screening,
  lab results, patents, vulnerabilities, dockets, customs).
* 80 scaled variants: 20 new workflow domains × 4 profiles — `long`,
  `miss_param` (user omits an identifier; assistant must ask a clarifying
  question), `miss_func` (the final action tool is absent initially and is
  injected mid-conversation), and `hard` (all of the above plus extra
  verification/multi-turn steps).

Coverage tags in the 100-environment registry: `multi_turn_base` 100,
`long_context` 99, `miss_param` 46, `miss_func` 45, `irrelevance` 1, with 39
very-long-context cases (>=30k chars). One reference episode per environment
(seeds 0..99) yields **100 episodes, 490,712 tokens total**, captured once as
fp16 `l_out-19` / `result_norm` rows. All captured rollouts are at most about
17k tokens, so the 32k training window never truncates them. The training and
validation pools are splits of assistant-token positions from these same
100 reference episodes — BFCL is not used in any way during training.

### 4.2 BFCL V4 benchmark

BFCL V4 is the Berkeley Function-Calling Leaderboard, an agentic tool-use
benchmark in which a model converses with tools and must produce valid calls
with correct arguments under official scoring. We evaluate the categories
`irrelevance` (240 entries) plus four 200-entry multi-turn categories:

| category                  |   entries | what it tests                                                        |
| ------------------------- | --------: | -------------------------------------------------------------------- |
| `irrelevance`             |       240 | answer without calling a tool when no tool is appropriate            |
| `multi_turn_base`         |       200 | ordinary multi-turn tool use with correct arguments                  |
| `multi_turn_miss_func`    |       200 | a needed tool is missing initially / must be handled correctly       |
| `multi_turn_miss_param`   |       200 | a required argument is missing; assistant must ask for clarification |
| `multi_turn_long_context` |       200 | long tool outputs / long conversations                               |
| **total**                 | **1,040** | **all multi-turn + irrelevance entries**                             |

We also report a deterministic 60-entry subset (`Bshort`: 20 irrelevance + 10
from each multi-turn category) used for fast iteration. The backbone is served
locally by `llama-server` with the BFCL `mistral5-nano-FC` model config
(Mistral-style `[THINK]` / `[TOOL_CALLS]` output parsing), greedy decoding,
and the official `bfcl generate` + `bfcl evaluate` tools. For the ladder runs,
an OpenAI-compatible proxy renders each request with `/apply-template` and
`/tokenize`, erases the slot, runs the Option-2 capture/decode loop, and parses
the generated tool calls back into chat-completion messages.

## 5. Experimental results

### 5.1 Full BFCL V4 results (backbone: NemoChonk-95B-A7B, Q4_K_XL)

The ladder checkpoint is the final step (600) of the 32k-context, lr = 1e-6
run. The plain baseline is the same quantized backbone, same BFCL evaluator,
and greedy decoding without the ladder.

| category                  |         plain full run |        ladder full run |        delta |
| ------------------------- | ---------------------: | ---------------------: | -----------: |
| `irrelevance`             |      83.33 % (200/240) |      82.92 % (199/240) |     -0.42 pp |
| `multi_turn_base`         |      63.00 % (126/200) |      64.50 % (129/200) |     +1.50 pp |
| `multi_turn_miss_func`    |      54.00 % (108/200) |      59.00 % (118/200) |     +5.00 pp |
| `multi_turn_miss_param`   |       46.00 % (92/200) |       49.00 % (98/200) |     +3.00 pp |
| `multi_turn_long_context` |      56.00 % (112/200) |      56.00 % (112/200) |      0.00 pp |
| **Multi-turn overall**    |  **54.75 % (438/800)** |  **57.12 % (457/800)** | **+2.38 pp** |
| **All 1,040 entries**     | **61.35 % (638/1040)** | **63.08 % (656/1040)** | **+1.73 pp** |

The full run comprises 9,930 proxy requests, 55.2 M prompt tokens, 2.95 M
generated tokens, a 3.66% mismatch rate, and a maximum prompt of 67,901
tokens. The gain is positive overall and on three of the four multi-turn
categories; `multi_turn_long_context` ties exactly on the full set, and
`irrelevance` loses one entry out of 240. This is the first ladder checkpoint
that beats the plain backbone on the full BFCL V4 multi-turn + irrelevance set.

### 5.2 Ablation path on the Bshort subset

| checkpoint / recipe                               |      overall Bshort |          multi-turn | note                                       |
| ------------------------------------------------- | ------------------: | ------------------: | ------------------------------------------ |
| plain backbone                                    |     66.67 % (40/60) |     62.50 % (25/40) | no ladder                                  |
| 20 env, lr = 1e-5, max_len 8k, short RL           |     53.33 % (32/60) |     40.00 % (16/40) | long context collapses to 0 %              |
| 20 env, lr = 1e-5, max_len 8k, long RL (step 300) |     63.33 % (38/60) |     57.50 % (23/40) | long context recovers to 60 %              |
| 100 env, lr = 1e-6, max_len 8k, step 600          |     63.33 % (38/60) |     57.50 % (23/40) | same score profile as 20-env long RL       |
| 100 env, lr = 5e-6, max_len 8k, 1200 steps        |     55.00 % (33/60) |     47.50 % (19/40) | val accuracy 86.5 %, but closed-loop worse |
| **100 env, lr = 1e-6, max_len 32k, step 600**     | **70.00 % (42/60)** | **65.00 % (26/40)** | **first ladder above plain; +3.33 pp**     |

The 32k-context lr = 1e-6 run also improved the held-out validation gold-token
metrics (loss 0.8731 → 0.7925, accuracy 79.5% → 85.5%), while the lr = 5e-6
run reached lower loss (0.6349) and higher validation accuracy (86.5%) yet was
worse on BFCL Bshort (55.0%) and roughly doubled the proxy mismatch rate (7.61%
vs. 3.58–3.67%). This is direct evidence that **offline validation accuracy is
not a sufficient model-selection signal**; closed-loop evaluation matters.

### 5.3 Per-category behavior of the final checkpoint on Bshort

| category                  |        plain Bshort |   32k ladder Bshort |        delta |
| ------------------------- | ------------------: | ------------------: | -----------: |
| `irrelevance`             |     75.00 % (15/20) |     80.00 % (16/20) |     +5.00 pp |
| `multi_turn_base`         |      70.00 % (7/10) |      70.00 % (7/10) |      0.00 pp |
| `multi_turn_miss_func`    |      60.00 % (6/10) |      70.00 % (7/10) |    +10.00 pp |
| `multi_turn_miss_param`   |      40.00 % (4/10) |      50.00 % (5/10) |    +10.00 pp |
| `multi_turn_long_context` |      80.00 % (8/10) |      70.00 % (7/10) |    -10.00 pp |
| **Multi-turn overall**    | **62.50 % (25/40)** | **65.00 % (26/40)** | **+2.50 pp** |
| **All 60 Bshort entries** | **66.67 % (40/60)** | **70.00 % (42/60)** | **+3.33 pp** |

The Bshort sample is small (one entry = 1.67 pp), so the full 1,040-entry
result is the more reliable estimate; the direction of the two is consistent.

## 6. Generalization from synthetic environments to BFCL

The ladder is trained on **procedurally generated** tool-use episodes and
evaluated on **real BFCL entries** never seen during training. The transfer
pattern is informative:

* Gains are largest exactly on the axes represented in the training registry:
  `multi_turn_miss_func` (+5.0 pp full, +10 pp Bshort) and
  `multi_turn_miss_param` (+3.0 pp full, +10 pp Bshort), with a smaller gain
  on `multi_turn_base` (+1.5 pp full).
* `multi_turn_long_context` is represented (99/100 environments carry a
  long-context tag; 39 very-long cases), but the full-set effect is exactly
  neutral (56.00% → 56.00%). Long-context behavior is harder and remains the
  main weakness; on Bshort it is -10 pp.
* `irrelevance` has only 1 training environment by tag, and on full BFCL it
  slips by one entry (-0.42 pp), while Bshort gains +5 pp. With such thin
  training coverage, the result is best described as "no catastrophic
  forgetting" rather than a reliable improvement.

This pattern — gains where the synthetic environments cover a skill, parity
or small loss elsewhere, and no exposure to BFCL domain names or schemas —
supports the interpretation that the ladder learns a **generic behavioral
adjustment of the frozen hidden states** (when to ask a clarification, how to
emit missing-tool explanations, how to format calls) rather than memorizing
benchmark-specific tool names. At the same time, the lr = 5e-6 experiment and
the 3.66% closed-loop mismatch rate show the limitation of the offline bandit
formulation: once the model's own generations drift away from the reference
trajectory, the bias head has not been trained on those states. Online RL
(e.g. GRPO on 32k-context trajectories) is a natural next step.

## 7. Why these results support the feasibility objective

1. **Resource feasibility.** The trainable ladder has 18.9M parameters
   (0.02% of the 95B backbone); RL training took 3,300 s (0.92 GPU-h) on one
   MI250X with 8 cores, 30 GB job memory, and 13.1 GB peak host RSS. The
   complete final training recipe — one activation capture pass plus RL — costs
   about **2 GPU-h on a single GPU**, with no backbone weight updates.
2. **Positive zero-shot transfer.** On 1,040 unseen BFCL V4 entries the ladder
   improves the frozen backbone by **+1.73 pp overall and +2.38 pp on
   multi-turn**, with a **+3.33 pp** gain on Bshort. This is not a large
   absolute improvement, but it is a real, reproducible gain on a standard
   agentic benchmark with zero BFCL-specific training data.
3. **Deployability.** The backbone remains a stock quantized GGUF served by
   `llama-server`; the zero-initialized head means disabling the ladder
   recovers the exact backbone. The Option-2 loop keeps prefix caching
   (`prompt_n == 1` at every step) and costs ~8–9 ms/token extra on one GPU
   for both a 9B dense and a 95B MoE backbone, while mismatches are repaired
   without extra backbone forwards.
4. **Boundaries are explicit.** The gain is modest, long-context full-set
   performance is unchanged, validation over-optimization hurts closed-loop
   BFCL, and the offline bandit ignores distribution shift. These limits
   define a clear agenda (held-out environmental validation, online GRPO,
   better long-context coverage) rather than undermining the feasibility
   claim.

## 8. Training compute costs on a single GPU

| stage                                           | hardware                         | measured cost                          |           GPU-h |
| ----------------------------------------------- | -------------------------------- | -------------------------------------- | --------------: |
| static weight extraction (`nemo95b.static.npz`) | GENOA CPU, 120 GB                | 99 s (peak RSS 15.3 GB)                |               0 |
| model load for capture server                   | 1 × MI250X, 8 cores              | 477–504 s per server (53 GB GGUF)      | ~0.13–0.14 each |
| capture 100 envs (490,712 tokens)               | 1 × MI250X per shard, 4 shards   | 6.4–7.1 min capture/shard + model load |      ~1.2 total |
| RL train, 32k context, 600 steps                | 1 × MI250X, 8 cores, 30 GB RAM   | 3,300 s (55 min)                       |        **0.92** |
| RL train, 8k context, 600 steps (comparison)    | 1 × MI250X, 8 cores              | 6,205 s (1 h 43 m 56 s)                |            1.72 |
| RL train, lr 5e-6, 1200 steps (comparison)      | 1 × MI250X, 8 cores              | 12,213 s (3 h 23 m 33 s)               |            3.39 |
| **final training recipe (capture + 32k RL)**    | **1 × MI250X**                   | **< 1.5 h wall**                       |        **~2.1** |
| Bshort BFCL evaluation (inference only)         | 4 × 1 MI250X shards              | 42–61 min per shard                    |         2.8–4.1 |
| full BFCL evaluation (inference only)           | 24 + repair/fix shards, 1 × each | 3 h 45 min wall end-to-end             |    84.1 charged |

The full BFCL evaluation's 84.1 GPU-h is dominated by heavy sharding (24 LPT
shards, a 60-shard repair job, 11 single-entry fix jobs) for turnaround and
fault recovery, not by the ladder's per-token overhead. The training cost
itself is negligible compared with the evaluation campaign and with the
14,000 GPU-h allocation budget.

## 9. Comparison with training a qLoRA adapter on the same backbone

The following is an explicit **back-of-the-envelope estimate** (not an
experiment run in this project) for a rank-16 qLoRA adapter on the same
95B-A7B MoE backbone. We assume a 4-bit NF4 base with double quantization,
gradient checkpointing, and Adam on the adapters.

| dimension        | original ladder (measured)                  | qLoRA on 95B-A7B (estimate)                                    |
| ---------------- | ------------------------------------------- | -------------------------------------------------------------- |
| trainable params | 18.9M (0.02% of 95B)                        | rank-16 attention-only ~16M; with MLP/expert adapters ~0.2–2B+ |
| backbone         | frozen Q4_K_XL GGUF (53.4 GB), no backward  | frozen 4-bit NF4, full forward + backward through 40 layers    |
| GPU memory       | 13.1 GB host RSS; fits one MI250X partition | 4-bit weights ~49–55 GB; little room for 32k activations       |
| capture / data   | one frozen capture (490,712 tokens), reused | must recompute states; 490k tokens is tiny for 95B             |
| training compute | 0.92 GPU-h (600 RL steps, 3,300 s)          | ~20–60 GPU-h (est. 20–60×); on-policy rollouts add more        |
| single-GPU view  | fits; 32k context via token-budget batching | 32k context likely needs checkpointing/offload or 2–8 GCDs     |
| inference        | +8–9 ms/token; zero-init disables           | LoRA serving, or merge + re-quantize 95B (hours)               |
| main risk        | limited capacity; closed-loop shift         | overfit/forgetting; MoE expert adapters complex                |

The compute estimate assumes ~6 × 7B active FLOPs per token (forward+backward),
order 1.5 × 10^8 padded token rows for a 600-step offline run, and 30–100
TFLOP/s effective throughput on one MI250X GCD; it excludes attention's
quadratic term, optimizer overhead, and quantization dequantization costs.

The parameter counts can look similar if qLoRA only adapts attention
projections, but the key difference is structural: **LoRA still backpropagates
through the entire frozen 95B network**, whereas the ladder backpropagates
only through a 19M-parameter side network that reads precomputed activations.
That is why the resource gap is one to two orders of magnitude in compute,
not just a modest constant factor.

## 10. Limitations and conclusion

**Limitations.** (i) The offline contextual-bandit objective is trained only on
reference trajectories; closed-loop BFCL generation visits unseen states, and
the lr = 5e-6 run demonstrates that better teacher-forced accuracy can worsen
closed-loop behavior. (ii) The full-set improvement (+1.73 pp, 18 net entries)
is modest; we do not have paired per-entry confidence intervals, and the
60-entry Bshort differences are noisy. (iii) Long context ties on full BFCL
and is -10 pp on Bshort; irrelevance training coverage is a single
environment. (iv) Evaluation is on one quantized backbone and one checkpoint;
the synthetic training environments are not a held-out generalization test for
new synthetic environments. (v) The candidate action set is restricted to
top-16 tokens plus the gold token, which shapes the learned policy.

**Conclusion.** We have shown a complete, reproducible pipeline in which a
frozen 95B-A7B pretrained model is improved on BFCL V4 by training an
18.9M-parameter transformer ladder on one GPU for about 2 GPU-h of total
training compute. The ladder is a standard two-layer causal transformer with
cross-attention to two frozen backbone activation streams and a zero-initialized
bias head; it is trained with a simple offline REINFORCE objective with an
exact expected baseline, and it transfers zero-shot from 100 procedural
training environments to unseen BFCL entries (+1.73 pp overall, +2.38 pp
multi-turn, +3.33 pp on the 60-entry subset). The approach fits comfortably on
a single GPU and avoids the tens of GPU-hours and multi-GPU/offload
requirements that a qLoRA adaptation of the same backbone would demand. The
remaining challenges are clear — closed-loop distribution shift, long-context
coverage, and statistical robustness — and point naturally to online RL on
long-context trajectories as the next step.
