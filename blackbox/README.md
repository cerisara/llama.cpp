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
