# Black-box transformer ladder (Option 2)

Prompt-rewrite implementation of the 2-layer transformer ladder.  The ladder
takes sequences of frozen backbone token embeddings, causal self-attends, and
cross-attends `l_out-19` in layer 1 and `result_norm` in layer 2.  Its
zero-initialised output head produces a bias added to `result_norm` before the
frozen LM head.

| file                     | role |
| ------------------------ | ---- |
| `ladder_model.py`        | NumPy + PyTorch transformer ladder, incremental KV state, save/load |
| `static_weights.py`      | one-time GGUF extraction of `token_embd`/`output.weight` |
| `capture_log.py`         | capture_inline gzip framing reader/writer, incremental `mark/read_since` |
| `server.py`              | launch/health-stop capture_inline `llama-server`, `/completion` client |
| `generate.py`            | prompt-rewrite decode loop with prefix-cache checks and telemetry |
| `train.py`               | teacher-forced CE training/evaluation on captured rollouts |
| `gate.py`                | incremental/zero-bias/capture/forced-mismatch/cache-miss gates |
| `bench.py`               | per-step time/memory breakdown |
| `environments/`          | 20 procedural BFCL-style tool-use environments, incl. 10 very-long-context (TODO2) |
| `rl_environments.py`     | multi-env RL trainer on captured env activations (bandit/REINFORCE, `max_len=8192`) |
| `adastra/rl_envs_adastra.py` | Adastra capture+RL runner for the 20 environments |

Typical flow:

```bash
# one-time static model artifact
python3 -m blackbox.train --model MODEL.gguf --static-out model.static.npz \
    --rollouts rollouts/ --out ladder.pt

# unit gates (synthetic, no server/GPU)
python3 -m blackbox.gate --unit

# decode with the capture_inline server
python3 -m blackbox.generate --model MODEL.gguf --static model.static.npz \
    --ladder ladder.pt --prompt "Hello" --max-new 64 --ngl 99

# benchmark against the plain server loop
python3 -m blackbox.bench --model MODEL.gguf --static model.static.npz \
    --ladder ladder.pt --prompt "Hello" --max-new 32 --plain
```

Legacy `seq_ladder` imports remain available via the top-level
`seq_ladder.py` compatibility wrapper.

## Procedural BFCL-style environments (TODO2)

`blackbox/environments/` implements 20 deterministic environments covering the
TODO2 training axes: missing required arguments (ask before calling), a tool
injected mid-conversation after explaining the capability gap, long-context
tool outputs padded with irrelevant decoys, irrelevant requests (no tool call),
and varied system prompts plus native/JSON/XML prompt wrappers.

The first 10 (`domains.py`) are short/medium-context tasks:

| environment             | training focus |
| ----------------------- | -------------- |
| `flight_booking`        | missing date + passenger name, padded flights, exact booking ID |
| `hotel_reservation`     | missing `book_hotel` injected after search |
| `calendar_assistant`    | missing date/time window, busy-slot extraction, event creation |
| `shopping_orders`       | long noisy order list, exact order ID + refund |
| `email_manager`         | padded contact lookup, missing `send_email` injected |
| `file_workspace`        | find production config, noisy file read, exact text patch |
| `database_crm`          | missing plan/domain, unambiguous CRM record update |
| `weather_irrelevance`   | irrelevant questions answered without tools; missing city asks |
| `support_ticket`        | noisy tickets + amounts, missing `issue_refund` injected |
| `music_playlist`        | missing playlist name, top-genre track extraction, create/play |

The 10 new very-long-context environments (`long_context.py`, metadata
`very_long_context=True`, `min_long_context_chars=30000`) each emit **two
padded tool outputs** (hundreds of decoy records, ~35-40k tool chars total,
typically ~12-15k tokens per episode) so `max_len=8192` windows train genuine
long-range extraction. They cover base, missing-parameter, and missing-tool
workflows:

| environment                    | training focus |
| ------------------------------ | -------------- |
| `incident_log_audit`           | huge log dump + trace spans, exact log/trace IDs, open incident |
| `contract_clause_review`       | huge clause repository + revision history, exact clause, flag legal |
| `inventory_warehouse_pick`     | ask warehouse/qty, huge lot table + movements, exact lot/bin reserve |
| `wiki_knowledge_lookup`        | huge wiki hits + revisions, missing `submit_wiki_edit` injected |
| `fraud_screening`              | huge transaction table + watchlist alerts, exact alert, file SAR |
| `lab_result_review`            | ask follow-up date, huge lab results + history, schedule follow-up |
| `patent_prior_art`             | huge patent hits + claims, exact patent/claim, submit prior art |
| `cyber_vuln_packages`          | huge manifest + advisory list, exact vulnerable package, pin version |
| `legal_docket_research`        | huge docket hits + filing history, exact filing, file notice |
| `customs_shipment_audit`       | huge shipment list + documents, missing `release_shipment` injected |

```bash
python3 -m blackbox.environments list
python3 -m blackbox.environments selftest
python3 -m blackbox.environments sample --env hotel_reservation --seed 3 --format native
python3 -m blackbox.environments generate --n 100 --seed 0 \
    --out env_rollouts.jsonl --text-out env_texts --text-format native
```

Each episode exports `system_prompt`, `initial_tools`, full reference
`messages` (user/assistant/tool/tool_injection), `metadata` (missing params,
injected tool, target IDs, required tool sequence) and `render(fmt)` for
`native`, `json` and `xml`; `to_openai_request()` emits a chat-completions
payload.  `validate_episode()` and `score_trajectory()` check reference
invariants and grade candidate model trajectories.

### Multi-environment RL on Adastra

`rl_environments.py` captures one rendered episode per environment with
`capture_inline` (all 20 rendered in native/JSON/XML wrappers), extracts every
assistant-token state (causal window of token embeddings + `l_out-K` /
`result_norm` rows), then runs policy-gradient RL with all 20 environments in
every batch (restricted candidate set = current top-M + gold token, unbiased
REINFORCE baseline `p(gold)`, entropy + bias regularisation).  The run is:

```bash
# on the Adastra login node
sbatch /lus/home/CT10/cad18201/ccerisara/xp/rl_envs.sh
```

First run (job `6439594`, 1x MI250X): server load + capture of 30,281 tokens
across 10 episodes + 300 RL steps in 80 s; artifacts under
`.../xp/data/rl_envs/` (`rl_envs_rollouts.pkl`, `ladder_rl_envs.pt`,
`rl_envs_metrics.jsonl`).  Held-out eval (40 gold-token positions, initial
loss 0.715 / acc 0.750) showed lr=1e-3 overfits badly (final 1.279 / 0.675).

LR sweep (job `6439860`, same rollouts, 300 steps each, eval every 10 steps):

| lr | best val loss (step) | best val acc (step) | final loss / acc |
| ---: | ---: | ---: | ---: |
| 1e-5 | 0.580 (290) | 0.850 (280) | 0.582 / 0.825 |
| 3e-5 | 0.572 (160) | 0.850 (180) | 0.614 / 0.825 |
| 1e-4 | 0.585 (90) | 0.850 (90) | 0.778 / 0.800 |
| 3e-4 | 0.657 (80) | 0.850 (200) | 1.358 / 0.725 |
| 1e-3 | 0.714 (220) | 0.800 (220) | 1.279 / 0.675 |

Use `lr=1e-5` for stable 300-step training (`ladder_rl_envs_lr1em05.pt`), or
`lr=3e-5` with early stopping around step 160-180.  Per-run metrics/checkpoints
are `.../rl_envs_metrics_lr*.jsonl`, `.../ladder_rl_envs_lr*.pt`,
`.../rl_envs_lr_sweep.json`.

### 20-env very-long-context RL run (2026-12-26)

Jobs: capture `6442387` (1x MI250X, 482 s server load), train `6442674`
(1x MI250X, 300 steps, lr=1e-5, max_len=8192, wall 1365 s).  Captured
**168,059 tokens** across 20 episodes (10 old + 10 very-long-context,
12.2k-15.3k tokens each).  Held-out eval (80 positions, 4/env):

| step | val loss | val acc |
| ---: | ---: | ---: |
| 0 (initial) | 0.5165 | 0.800 |
| 25 | 0.5054 | 0.800 |
| 50 | 0.4831 | 0.812 |
| 75 | 0.4711 | 0.838 |
| 100 | 0.4601 | 0.850 |
| 125 | 0.4217 | 0.887 |
| 150 | 0.4154 | 0.887 |
| 175 | 0.4036 | 0.887 |
| 200 | **0.3999** | **0.887** |
| 225 | 0.4139 | 0.887 |
| 250 | 0.4164 | 0.887 |
| 275 | 0.4102 | 0.875 |
| 300 (final) | 0.4144 | 0.838 |

Artifacts under `$XP/data/rl_envs_long/` (`ladder_rl_envs.pt`,
`rl_envs_rollouts.pkl` 2.0G, `rl_envs_metrics.jsonl`,
`rl_envs_train.json`, `rl_envs_episodes.jsonl`).  Scripts:
`blackbox/adastra/rl_envs_long_capture.sh` and `rl_envs_long_train.sh`.
