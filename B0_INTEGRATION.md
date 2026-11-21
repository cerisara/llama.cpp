# Wiring mode A+ (`CAPTURE_ACTIVS`) into `b0.py`

Status: **applied** (2026-11-21) in `/home/xtof/git/researchplm/luciole/b0.py`:
`class InlineServer(GraphServer)` + a one-pass `generate_and_capture()`;
`GraphServer.complete()` and `sample_rollout()` now return the same dict shape.
Validated end-to-end with a small run (`--iters 1 --d0-questions 4 ...`): no
capture failures, 12 rollouts re-generated+captured in 34 s (vs ~7.3 s/rollout
= generate 3.4 s + capture 3.9 s with the old two-phase path on this box).

This file keeps the patch (for reference / other callers) and the caveats.

The C++ side already exists in this worktree (`capture_inline` branch):
`src/llama-context.cpp:capture_ubatch()` writes, per `llama_decode()` ubatch,
`inp_tokens` + `l_out-19` + `result_norm` chunks in the exact `ActivsSaver`
format, and `capture_inline.py:read_rollout()` turns them back into the fields
`b0.py:capture_rollout()` produced (`prompt_ids`, `gen_tokens`, `targets`,
`lrows`, `nrows`, `n_gen`).

## What disappears

* `CaptureServer` (`xllamacpp.py` + `posix_ipc` shm + 2 semaphores + python
  `LadderHandler` thread) — no longer used for capture.
* the teacher-forcing second pass (`cap.prefill(ids)` with `n_predict=0`) and
  its 240 s timeout / 500-error tolerance / 2-attempt restart loop;
* `ChunkReader`/`reader.drain()`/`reader.compact()` — `capture_inline.py`
  seeks to an offset instead;
* `LOGITS_ALL=1` (the writer always captures every row) and `TOKNOD`.

Generation and capture become **one** request on **one** server: the rollout is
generated at full graph speed while its rows are written to disk, so iteration
time goes from `gen + capture` (626 s + 709 s on the Titan X) to ~`gen`.

## Patch

```python
# ---- b0.py, constants ------------------------------------------------------
LLAMACPP_INLINE = "/home/xtof/git/llama.cpp_inline"          # capture_inline branch
INLINE_SERVER  = os.path.join(LLAMACPP_INLINE, "build_inline/bin/llama-server")

import capture_inline as ci          # add to sys.path if needed:
sys.path.insert(0, LLAMACPP_INLINE)

# ---- b0.py, new server class ----------------------------------------------
class InlineServer(GraphServer):
    """Graph-mode server (build_inline) that ALSO dumps the rows to ACTIVS.

    Same env as GraphServer + CAPTURE_ACTIVS. No callback, no shm, no python:
    the plain fast path is kept, so generation is not slowed down."""

    def start(self):
        free_port(GRAPH_PORT)
        open(os.path.join(LLAMACPP_INLINE, "layers2save"), "w").close()  # plain
        with open(ACTIVS_INLINE, "wb"):   # truncate: one file per iteration
            pass
        env = dict(os.environ, DETSON_OFF="1", CAPTURE_ACTIVS=ACTIVS_INLINE)
        if self.mlp_path:
            subprocess.run([os.path.expanduser("~/envs/transformers/bin/python3"),
                            os.path.join(ROOT, "../ladder/cppladder_export_graph.py"),
                            "--mlp", self.mlp_path, "--out", GRAPH_BIN],
                           check=True, capture_output=True)
            env["LADDER_BIN"] = GRAPH_BIN
            env["LADDER_LAYER"] = str(LADDER_LAYER)
        self.proc = subprocess.Popen(
            [INLINE_SERVER, "-m", MODEL, "-ngl", "99", "-c", str(CTX),
             "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
             "--port", str(GRAPH_PORT), "--no-webui", "--no-warmup"],
            stdout=open(SRVLOG, "w"), stderr=subprocess.STDOUT, env=env,
            preexec_fn=os.setsid)
        dt = wait_health(GRAPH_PORT, SRVLOG)
        log(f"inline capture server ready in {dt:.0f}s (ladder={self.mlp_path})")

    def complete(self, prompt, max_new=MAX_NEW, temperature=TEMP, top_p=TOP_P):
        off = ci.mark(ACTIVS_INLINE)                # BEFORE the request
        j = _post_retry(f"http://127.0.0.1:{GRAPH_PORT}/completion", {
            "prompt": prompt, "n_predict": max_new, "temperature": temperature,
            "top_p": top_p, "cache_prompt": False, "return_tokens": True,
            # NO im_end stop: it must come back as a token, see Caveats
            "stop": ["<|im_start|>"], "seed": -1})
        toks = list(j.get("tokens", []))
        ids  = tok_ids(prompt)                      # prompt length
        rec  = ci.read_rollout(ACTIVS_INLINE, off, len(ids), toks)
        if rec["gen_tokens"] != toks or len(rec["lrows"]) != len(toks):
            raise RuntimeError("capture/response mismatch (%d rows, %d tokens)"
                               % (len(rec["lrows"]), len(toks)))
        return {"text": j.get("content", ""), "tokens": toks,
                "prompt_ids": rec["prompt_ids"], "targets": rec["targets"],
                "lrows": rec["lrows"], "nrows": rec["nrows"],
                "n_gen": rec["n_gen"]}

# ---- b0.py, generate_and_capture ------------------------------------------
def generate_and_capture(items, label):
    """One pass: generate each rollout with the CURRENT ladder and keep the
    rows the C++ server dumped for it. No second teacher-forcing pass."""
    g = InlineServer(mlp_path=MLPFILE)
    g.start()
    t0, out = time.time(), []
    for n, r in enumerate(items):
        q = train[r["qidx"]]["question"]
        rec = sample_rollout(g, q, TEMP)        # must return the full dict
        r["question"], r["text"], r["tokens"] = q, rec["text"], rec["tokens"]
        r["pred"] = rec["pred"]
        r["correct"] = rec["pred"] == r["gold"]
        r["prompt_ids"] = rec["prompt_ids"]
        r["targets"]    = rec["targets"]
        r["lrows"]      = rec["lrows"]
        r["nrows"]      = rec["nrows"]
        r["n_gen"]      = rec["n_gen"]
        out.append(r)
        if (n + 1) % 20 == 0:
            log(f"  [{label}] generated+captured {n + 1}/{len(items)} "
                f"({time.time() - t0:.0f}s)")
    g.stop()
    return out
```

`sample_rollout()` must be adapted to forward the extra fields from
`g.complete()` (it currently returns `text`, `tokens`, `pred` only).

## Caveats

* **No `<|im_end|>` stop string.** The last sampled token is never decoded, so
the file holds exactly as many rows as `/completion` returns tokens. With
`stop: ["<|im_end|>"]` the server cuts `im_end` from `tokens` and the row that
predicts it would be missing -- the alignment `rows[k] <-> tokens[k]` breaks.
Let the server stop on EOS instead (`im_end` is the eos token and is then
returned as the last token, exactly like the old teacher-forced file), and keep
only `<|im_start|>` in `stop` as a runaway guard. Consequence: `n_gen =
len(tokens) - 1`, identical to the old `len(gen) - 1`.
* **KV cache type.** Today capture runs with `--cache-type-k/v q8_0` (`-c 30000`
  in `xllamacpp.py`) while generation runs f16 (`-c 8192`). Fused mode forces a
  single choice: keep `q8_0` to save VRAM (rows then match the old capture
  path), or drop both flags for f16 (rows match the *generation* path exactly,
  at ~2× KV memory). Pick one and stick to it: runs are only comparable within
  one setting.
* **Prompt caching.** `cache_prompt` must stay `False` (it already is), else the
  server reuses the KV of the previous request and the prefill ubatches no
  longer sum to the prompt length → `read_rollout()` raises. That is a
  deliberate guard, not a bug.
* **Truncated chunks.** If a request dies mid-generation the file may end with a
  partial chunk; `read_chunks()` stops there, so `read_rollout()` sees fewer
  decode triples than the tokens the server returned → the check above raises
  and the rollout is dropped (instead of the old "restart the capture server"
  loop, which existed only because the shm handshake could deadlock).
* **File size.** Rows are written as f32 in a *stored* deflate (uncompressed but
  valid gzip): real rows compress only ~1.07x and gzip level 1 runs at 16 MB/s
  (400 ms per 200-token prefill) vs 650 MB/s at level 0 (~10 ms). So expect
  ~11 MB per rollout (240-token prompt + 100 generated), ~3.7 GB per iteration;
  the file is truncated at each `start()`. Old mode-B files are ~7% smaller.
  `b0.py` therefore keeps it in **`/dev/shm`** (`ACTIVS_INLINE`), not in
  `logdir/`: writing 11 MB per rollout to the (94%-full) disk would cost
  ~100 ms/rollout, and the file is only read back by the same process.
* **Arch.** Only `nemotron_h` / `qwen35` are wired. On any other arch the server
  logs `capture: no capture hook in this arch graph` and generates normally
  (no rows) — the smoke test fails loudly in that case.
* **Numerics check.** Already done on CPU for `result_norm`:
  `capture_inline_gate.py` gives max |torch logprob - llama.cpp logprob| =
  4.6e-3 and argmax == sampled token 24/24, the same tolerance as
  `b0.py:phase_gate()` GATE(1). For `l_out-19`, compare one rollout captured
  both ways (mode B vs mode A+ with the same KV type): `gen_tokens` identical
  and `np.allclose(lrows_a, lrows_b, atol=1e-2)` (f16 storage).
