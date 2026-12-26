# AGENTS.md — xtof's patched llama.cpp (research fork)

Read this before touching anything here. This is **not** a vanilla llama.cpp
checkout: it carries a working-tree patch used by the "ladder" side-network
research (test-time adaptation / rejection-sampling post-training of a frozen
quantized LLM), and it is normally **in use by live experiments**.

## 1. What this fork is currently

The research (see `../researchplm/ladder/` and `../researchplm/luciole/`)
freezes a quantized backbone (served by `llama-server`) and adds a small dense
"ladder" MLP applied **after the last block, before the LM head**:

```
x   = concat(l_out-K , result_norm)          # K = LADDER_LAYER, default 19
b   = vals @ (keys . x / ||x||)              # dense cosine gate (no relu/thr)
y   = result_norm + b                        # y feeds output.weight (the logits)
```

To train that ladder (and the reward head on top of it), the experiments need
two extra capabilities that stock llama.cpp does not have:

1. **Dump intermediate activations** (`l_out-19`, `result_norm`) out of a
   forward pass — for reward features and for the SFT targets.
2. **Inject the ladder at inference time**, fast enough to be used in a
   rollout loop (generation + eval).

Hence the patch. Consumers (do not break their expectations):

| consumer                                | file                              | what it needs                      |
| --------------------------------------- | --------------------------------- | ---------------------------------- |
| `luciole/b0.py run`                     | `~/git/researchplm/luciole/b0.py` | mode A + **A+** (since 2026-11-21) |
| `luciole/b0.py gate` / `setup`          | same file                         | mode A + mode B (unchanged)        |
| `luciole/xp_sqa*_base.py`               | same dir                          | plain server (mode A, no ladder)   |
| `ladder/fqbench.py`, `ladder/train*.py` | `~/git/researchplm/ladder/`       | mode B                             |
| `ladder/cppladder_*`                    | same dir                          | mode C                             |

### Repository state (important)

* branch: `sharedram2026` (base: `ggml-org/llama.cpp`).
* remotes: `origin` = upstream ggml-org, `a` = `github:cerisara/llama.cpp`.
* **The patch is committed**: `15c53ffad` (llama.cpp + `xllamacpp.py`), the
  `xllamacpp.py` robustness fixes came in through the merge `c1f1b1cff`, and
  `430d63bae` added `AGENTS.md` + `README.xtof.md`. So a fresh clone of HEAD
  already contains the three modes and both docs.
  **Still untracked**: `tools/server/cppladder_ladder.h` and
  `tools/server/cppladder_server.cpp` (mode C needs the header!) — a fresh
  clone of HEAD **cannot build mode C**. Copy them from
  `../researchplm/ladder/` (or from this working tree) first.
  Do not run `cppladder_deploy.sh` blindly either: it does
  `git checkout HEAD -- tools/server/server.cpp xllamacpp.py` (safe now) but it
  also regenerates those two files from `../researchplm/ladder/` — check the
  diff before rebuilding.
* `tools/server/cppladder_server.cpp` is currently a **byte-identical copy of
  `tools/server/server.cpp`** (a build artefact of `cppladder_gen.py`); the
  canonical sources live in `../researchplm/ladder/` (`cppladder_*.py`,
  `cppladder_ladder.h`, `cppladder_server.cpp`).
* `README.xtof.md` is a short **layman/user guide** (no internals: they live
  here and in `../researchplm/ladder/cppladder_README.md`). The shared-memory
  handshake internals are documented in §7 below.

## 2. The runtime modes

The **build is the same for A/B/C** (`build/` and `build_g/` are configured
identically — diff their `CMakeCache.txt`: only a cosmetic `LLAMA_CURL` entry
differs). The mode is selected **at runtime** by environment variables plus the
contents of the file `layers2save` **in the process' current working
directory**. Selection logic: `tools/server/server.cpp:555-645`
(`llama_server()`).

| #      | name                 | python needed?       | what it does                                               |
| ------ | -------------------- | -------------------- | ---------------------------------------------------------- |
| **A**  | plain / graph mode   | no                   | plain fast path; ladder optionally in-graph (`LADDER_BIN`) |
| **B**  | python capture (shm) | yes (`xllamacpp.py`) | dumps `layers2save` tensors to shm; waits for python       |
| **C**  | native C++ ladder    | no                   | same hook, ladder computed in C++ (no shm/python)          |
| **A+** | A + inline capture   | no                   | **other fork** (`capture_inline`), `CAPTURE_ACTIVS=<p>`    |

Callback functions (see §8): mode B = `detsoncb_share_activs`, mode C =
`detsoncb_ladder_cpp`.

A "pure C++ capture to disk" (no python, no shm) **does not exist in this
tree**: it lives in the separate worktree `/home/xtof/git/llama.cpp_inline`
(branch `capture_inline`, build `build_inline/`, see §2bis and §8). The old
remote branch `a/saveacts` (2025-11-26, `examples/eval-callback/`) is a dead
end: it appends `int32 ne0, ne1` + raw f32 to `activs.bin`, a format
`b0.py:ChunkReader` cannot read. Do not resurrect it.

### Mode A — plain server / in-graph ladder

```bash
cd /home/xtof/git/llama.cpp
: > layers2save                      # keep it empty/absent (see gotchas)

# A0: plain server, no ladder (this is what xp_sqa*_base.py uses)
DETSON_OFF=1 ./build_g/bin/llama-server \
    -m /home/xtof/ggufs/Luciole-8B-Instruct-1.1-Q4_K_M.gguf \
    -ngl 99 -c 8192 --port 8082 --no-webui --no-warmup

# A1: same + ladder folded into the graph
~/envs/transformers/bin/python3 ../researchplm/ladder/cppladder_export_graph.py \
    --mlp logdir/xp_xxx_mlp.pt --out logdir/xp_xxx_graph.bin [--alpha 1.0]
DETSON_OFF=1 LADDER_BIN=/abs/path/xp_xxx_graph.bin LADDER_LAYER=19 \
    ./build_g/bin/llama-server -m MODEL.gguf -ngl 99 -c 8192 \
    --port 8082 --no-webui --no-warmup
```

* `LADDER_BIN` format (`cppladder_export_graph.py`): little-endian
  `int32 magic 'LADW' (0x4C414457)`, `int32 din = 2*n_embd`, `int32 hdim = n_embd`,
  then `f16 W[hdim*din]` with `W = alpha * vals @ keys^T / sqrt(din)`, so that
  `W @ rms_norm(x) == vals @ (keys . x/||x||)`.
* Loaded by `llama_model_base::load_ladder_weight()` (`src/llama-model.cpp:1834`),
  allocated on the **same backend buffer type as `output.weight`** (so it lands
  on the GPU), injected in the arch graph:
  * `src/models/nemotron-h.cpp:231` (after `build_norm(output_norm)`) and
    `:328` (capture of `l_out-K` in `build_ffn_layer`);
  * `src/models/qwen35.cpp:221` and `:206`.
  **Only these two architectures have the hook.** On any other arch the weight
  loads and the stderr line prints, but nothing is injected.
* `LADDER_LAYER` defaults to 19 (and falls back to 19 if out of range).
* Verify in stderr: `ladder: <path> (8192x4096 f16) on CUDA0, injected at l_out-19`.
* Verified equivalence: greedy outputs are token-identical to the mode-B/python
  ladder (f16 rounding flips no argmax); the ggml scheduler reuses the captured
  graph including the ladder ops.
* `DETSON_OFF` is **mandatory** here: without it the eval callback is installed
  unconditionally and the per-node launch/sync overhead makes prefill ~6x
  slower (see §6).

### Mode A+ — inline capture to disk (the `capture_inline` fork)

Generation and capture in **one** pass: llama.cpp writes the rows itself, so
there is no python proxy, no shared memory, no teacher-forcing re-run and no
per-node sync. This lives in a **separate worktree** so that live experiments
using `build/` and `build_g/` are never disturbed:

| what     | value                                                                |
| -------- | -------------------------------------------------------------------- |
| worktree | `/home/xtof/git/llama.cpp_inline`                                    |
| branch   | `capture_inline` (off `373a87d50`), tip `5ea81965e`                  |
| build    | `build_inline/` (`Release`, `GGML_CUDA=ON`, `GGML_NATIVE=ON`, +zlib) |
| server   | `build_inline/bin/llama-server`                                      |
| docs     | `AGENTS.md`, `README.xtof.md`, `B0_INTEGRATION.md` (there)           |

```bash
cd /home/xtof/git/llama.cpp_inline
: > layers2save                                   # plain mode
DETSON_OFF=1 CAPTURE_ACTIVS=/abs/path/activs.bin \
  ./build_inline/bin/llama-server -m MODEL.gguf -ngl 99 -c 8192 \
      --port 8082 --no-webui --no-warmup
```

Every `llama_decode()` ubatch appends three chunks in the **same gzip framing as
`ActivsSaver`** (so `b0.py:ChunkReader`, `ladder/train.py` and
`ladder/read_activs.py` read the file unchanged):

| chunk         | shape         | content                                    |
| ------------- | ------------- | ------------------------------------------ |
| `inp_tokens`  | `(1, n)`      | ids fed to the model (f32)                 |
| `l_out-19`    | `(n, n_embd)` | block-19 rows                              |
| `result_norm` | `(n, n_embd)` | final-norm rows, **before** the ladder add |

**How `b0.py` uses it** (`class InlineServer(GraphServer)`): `start()` truncates
`ACTIVS_INLINE` (`/dev/shm/xp_b0_rejsamp_activs.bin`) and launches
`build_inline/bin/llama-server` with `DETSON_OFF=1 CAPTURE_ACTIVS=...` (plus
`LADDER_BIN`/`LADDER_LAYER` when the ladder is folded in); `complete()` takes
`off = capture_inline.mark()` **before** the request, POSTs `/completion`, then
`capture_inline.read_rollout(ACTIVS_INLINE, off, n_prompt, tokens)` returns
`prompt_ids / gen_tokens / targets / lrows / nrows / n_gen`. `generate_and_capture()`
is now a single pass (the old `CaptureServer` + `capture_rollout()` remain only
for `b0.py gate`/`setup`).

**Rules that are easy to get wrong**

* **Never put `<|im_end|>` in the `stop` list.** The last sampled token is never
  decoded, so the file holds exactly `len(tokens)` rows; with the stop string,
  `im_end` is cut from `tokens` and the row predicting it is lost. Let EOS stop
  the server (`im_end` = 261 is the eos token and comes back as the last
  token), keep only `<|im_start|>` as a runaway guard. Then
  `targets == tokens` and `n_gen = len(tokens) - 1`, exactly like the old
  teacher-forced file.
* **llama-server splits the prompt** into several ubatches (typically `n-4` then
  `4`, and it may decode a couple of dummy tokens first), so the prefill is not
  the first triple: `read_rollout()` looks for the run of ubatches whose token
  counts sum to `n_prompt` (taken from `/tokenize`).
* `cache_prompt` must stay `False`, else the KV reuse makes the ubatches no
  longer sum to the prompt and `read_rollout()` raises (deliberate guard).
* **KV type**: `b0.py` uses the default f16 KV for generation; the old capture
  path used `q8_0` (`xllamacpp.py -c 30000`). Rows are only comparable within
  one setting — do not mix.

**Measured cost** (`capture_inline_bench.py`, Titan X, 291-token prompt / 61
generated tokens): **+3.1% prefill, +0.4% decode, +0% wall**. `CAPTURE_PROF=1`
prints per-ubatch timings. Two design points that make this possible:

* the two row tensors are marked `ggml_set_output()` by the arch graph (the same
  `l_out-K` hook as the ladder) and copied with
  `ggml_backend_tensor_get_async()` into a **pooled pinned host buffer**; the
  file is written later from `llama_context::synchronize()`, i.e. at the sync
  the server already does after a prefill and after every decode. Reading
  synchronously inside `decode()` instead costs **+26% prefill** (it drains the
  GPU and destroys the CPU-graph-build/GPU-compute overlap);
* the chunks are written with **stored** deflate (`Z_NO_COMPRESSION`): real
  activation rows compress only ~1.07x and gzip level 1 runs at 16 MB/s
  (~400 ms per 200-token prefill) vs 650 MB/s at level 0. Still a valid gzip.

**Validation** (CPU and GPU): `capture_inline_gate.py` compares torch logprobs
computed from the captured `result_norm` with llama.cpp's own `n_probs`:
max |diff| = 1.2e-3 on GPU (4.6e-3 on CPU), argmax == sampled token 24/24 — the
same tolerance as `b0.py:phase_gate()` GATE(1). `capture_inline_smoke.py` checks
the framing/alignment. A full small `b0.py run` completes with no capture
failures (12 rollouts re-generated+captured in 34 s, vs ~7.3 s/rollout for
generate-then-capture before).

### Mode B — python capture via shared memory (the "detson" path)

```bash
cd /home/xtof/git/llama.cpp
printf 'l_out-19\nresult_norm\n' > layers2save   # trailing newline on every line!

LOGITS_ALL=1 PYTHONUNBUFFERED=1 \
  ~/envs/transformers/bin/python3 xllamacpp.py \
      --model MODEL.gguf --port 8261 --activs /abs/path/activs.bin
```

* `xllamacpp.py` is the **only** legal client: it starts the patched
  `./build/bin/llama-server` (hard-coded path, port **8257**, `-c 30000`,
  `--cache-type-k/v q8_0`, `--temp 0`, `-ngl 99` for dense models) and drains
  `/dev/shm/ring_buffer_demo` + `/dev/shm/sem.{c2py,py2c}_sem` from a python
  thread. It exposes an HTTP proxy on `--port` and optionally writes every
  dumped tensor to `--activs` (gzip chunks: `int32 ndim`, `int32[ndim] shape`,
  `int32 len(name)`, name, `int64 len(gz)`, gzip(f32 data)) — this is the format
  `b0.py:ChunkReader` and `train.py` read.
* `LOGITS_ALL=1` is required when you need rows for **every** prompt token: it
  sets the server output limits to `{n_batch, n_batch}`
  (`tools/server/server-context.cpp:43`), otherwise `output_reserve()` asserts
  as soon as a prefill wants logits for more tokens than `n_parallel*(1+n_draft)`.
* `layers2save` semantics (read from cwd at `server.cpp:596`):
  * every listed name is dumped (`detson_send_tensor`) when its node is
    computed;
  * **the LAST listed name is special**: after the python reply its tensor is
    overwritten in place from the shm buffer (`detsavelayer[i+1] == NULL`), so
    the python handler can modify the final embedding. Earlier entries are
    send-only.
  * each line is truncated by `line[strlen(line)-1]=0`, i.e. it strips the last
    character (assumed `\n`): **the file must end every line with a newline**,
    and an empty line terminates the list.
* Blocking contract: for every matched node the C++ side does `sem_post` then
  **`sem_wait`** — graph evaluation is frozen until python answers. A non-empty
  `layers2save` with **no** `xllamacpp.py` client = the server hangs forever.
* Shutdown: the server writes `424242.0f` in slot 0 and posts the semaphore;
  python sees the sentinel and stops. `xllamacpp.py` also `rm -f`s stale
  `/dev/shm/sem.*` on start.
* The listener thread is a **daemon** with a `stopped` Event: it acquires
  `/c2py_sem` with a 0.5 s timeout in a loop, so a SIGTERM-killed server (which
  never posts the sentinel) cannot wedge it, and every shutdown path does
  `stopped.set(); join(timeout=10)`.
* The OpenAI proxy **serializes** requests (`threading.Lock`): llama-server runs
  a single slot, so rollouts never interleave and the ladder pairing is exact.
  To run captures in parallel you must start several `xllamacpp.py` processes
  (different ports, and a distinct shm/sem name each — those names are
  hard-coded in both `xllamacpp.py` and `server.cpp`).
* Other env vars in this path: `TOKNOD=<node>` (also dump a matching *input*
  tensor of the node), `SAVE_EMB=<node>` (dump the unembedding matrix to
  `detembeds.bin`, requires `-ngl 0`), `NTOKS=<n>` (fixed `n_predict` in serve
  mode).
* Optional python-side ladder: `xllamacpp.py --ladder mlp.pt` installs
  `LadderHandler` (torch, per-token round trip through shm → **slow**, ~280
  ms/token on the Titan X). For speed use mode A or C instead.

### Mode C — native C++ ladder

```bash
cd /home/xtof/git/llama.cpp
printf 'l_out-19\nresult_norm\n' > layers2save
~/envs/transformers/bin/python3 ../researchplm/ladder/cppladder_export.py \
    --mlp logdir/xp_xxx_mlp.pt --out logdir/xp_xxx_cpp.bin

LADDER_CPP=/abs/path/xp_xxx_cpp.bin \
  ~/envs/transformers/bin/python3 xllamacpp.py --model MODEL.gguf --port 8261 ...
```

* Weights format (`cppladder_export.py`): `int32 magic 'LADR' (0x4C414452)`,
  `dhid, din, hdim, has_bias`, then f32 `keys[dhid*din]` (row-normalized),
  `vals[hdim*dhid]`, optional `vals_bias[hdim]`.
* The file is re-`stat()`ed at every `apply()` and **hot-reloaded** when its
  mtime changes (used by GRPO, where the policy changes between rollouts).
* Semantics = the fixed python handler: stash the last-token row of the first
  node (`l_out-19`), then at the second node (`result_norm`) add
  `vals @ (keys . xn)` with `xn = concat(prev, last)/||.||` to the **last-token
  row only**.
* `DETSON_OFF=1` may be set: it removes `cb_eval` only when it is *not*
  `detsoncb_ladder_cpp`, so mode C survives it.
* The `xllamacpp.py` in this tree must be the `cppladder` version: when
  `LADDER_CPP` **or `LADDER_GRAPH`** is set it uses `NoopHandler` (it prints
  `cppladder: ladder active natively in C++ (...) -> python handler skipped`),
  so the ladder is applied exactly once (not twice, python + C++).
  `LADDER_GRAPH` is for callers that go through `xllamacpp.py` while the ladder
  is folded in-graph via `LADDER_BIN`; it only prevents a double application
  (no script in `../researchplm` sets it today).
* Verify in stderr: `cppladder: native ladder installed from ... (nodes: ...)`
  and, with `#define CPPLADDER_TIMING 1` (default in `cppladder_ladder.h`),
  periodic `cppladder: cb(...) ... ms` lines.

### Runtime decision order (server.cpp:555-645)

1. Always (all modes): create `/dev/shm/ring_buffer_demo` (280 MB) and the two
   semaphores — even under `DETSON_OFF`.
2. `cb_eval = detsoncb_share_activs`, unless `SAVE_EMB` is set →
   `detsoncb_save_embeds`.
3. Read `layers2save` from **cwd** into `detsavelayer[]`.
4. If `LADDER_CPP` is set and `layers2save` lists ≥2 nodes → `cb_eval =
   detsoncb_ladder_cpp`.
5. If `DETSON_OFF` is set **and** `cb_eval != detsoncb_ladder_cpp` → `cb_eval =
   nullptr` (plain mode). Note step 2 installs the callback even when
   `layers2save` is empty — that is why plain runs must set `DETSON_OFF`.

## 3. Environment variable reference

| var                  | mode | effect                                                        |
| -------------------- | ---- | ------------------------------------------------------------- |
| `DETSON_OFF=1`       | A    | remove the eval callback → plain fast path (no per-node sync) |
| `LADDER_BIN=<path>`  | A    | f16 folded ladder matrix injected in-graph (`'LADW'`)         |
| `LADDER_LAYER=<n>`   | A    | block whose `l_out-n` feeds the ladder (default 19)           |
| `LADDER_CPP=<path>`  | C    | native C++ ladder weights (`'LADR'`, hot-reload)              |
| `LOGITS_ALL=1`       | B    | request logits/rows for every prefill token                   |
| `TOKNOD=<node>`      | B    | additionally dump a matching input tensor                     |
| `SAVE_EMB=<node>`    | B    | dump the unembedding matrix to `detembeds.bin` (`-ngl 0`)     |
| `NTOKS=<n>`          | B    | fixed `n_predict` in `xllamacpp.py` serve mode                |
| `LADDER_GRAPH`       | A    | python-side flag → `xllamacpp.py` uses `NoopHandler`          |
| `CAPTURE_ACTIVS=<p>` | A+   | (other fork) append tokens+rows to `<p>` per ubatch           |
| `CAPTURE_PROF=1`     | A+   | (other fork) per-ubatch capture timings on stderr             |

## 4. Build layout and rebuild rules

* `build/` — the capture build; **hard-coded** in `xllamacpp.py`
  (`llamacppdir + "/build/bin/llama-server"`). Older than `build_g/`.
* `build_g/` — the graph-mode build used by `b0.py:GraphServer`
  (`LLAMACPP + "build_g/bin/llama-server"`) and by `InlineServer`'s parent.
* `build_inline/` — **only** in the other worktree
  (`/home/xtof/git/llama.cpp_inline`); same flags as `build_g/` plus zlib for
  the `CAPTURE_ACTIVS` writer. Used by `b0.py:InlineServer`
  (`LLAMACPP_INLINE + "build_inline/bin/llama-server"`).
* Both are thin executables (~17 KB): the code lives in `libllama.so`,
  `libggml*.so` **inside the same build dir**, so the `.so` of a dir must be
  relinked together with its binary.
* **Never relink a build dir whose server is running**: GNU ld truncates output
  files in place, which corrupts the live process. Build in the other dir (or
  stop the server). Also restart the server after relinking — an already
  running one keeps the old `.so`.
* Typical commands:
  `cmake -B build -DGGML_CUDA=ON` then `cmake --build build --target llama-server -j`.
  On Jean Zay: `module load arch/h100` first; keep a second dir for safe
  rebuilds.
* The CUDA build is what matters (`-ngl 99`); the CPU-only path is untested here.

## 5. `layers2save` — the cwd trap

* It is read from the **process current working directory**, not from the build
  dir, and **`xllamacpp.py` only reads it** (it uses `layers[-1]` to know which
  node the python handler may modify). The *caller* writes it before launching
  the server: `b0.py:CaptureServer.start()` writes the two node names,
  `GraphServer.start()` truncates it, `xp_sqa*_base.py` truncates it. Never
  launch a mode-A server from a cwd where a stale non-empty `layers2save`
  exists **without** `DETSON_OFF`.
* Node names come from `cb(cur, "l_out", il)` (→ `l_out-19`) and
  `cb(cur, "result_norm", -1)` in `src/models/*.cpp`.

## 6. Performance notes (measured on lully, Titan X Pascal, 8B Q4_K_M)

| path                                     | rate                           | note                              |
| ---------------------------------------- | ------------------------------ | --------------------------------- |
| graph decode (`DETSON_OFF`+`LADDER_BIN`) | **40.7 tok/s** (24.6 ms/token) | bandwidth-bound                   |
| graph prefill                            | **350 tok/s** (2.86 ms/token)  |                                   |
| mode B capture prefill                   | **53 tok/s** (18.7 ms/token)   | ~6.5x slower than graph prefill   |
| python `LadderHandler`                   | ~280 ms/token                  | shm + 2 semaphores + interpreter  |
| native C++ ladder (9B, other box)        | ~145 ms/token                  | ~100 ms is callback infra         |
| mode A+ capture (fork, `CAPTURE_ACTIVS`) | +3.1% prefill, +0.4% decode    | pinned async copy, stored deflate |

The mode-B slowdown is **not** the python/gzip work: it comes from
`detsoncb_share_activs` returning `true` for **every** node in the `ask` phase
(`server.cpp:122`), which makes `ggml_backend_sched` launch **and device-sync
every node separately**. Measured: 3.7 s for a ~200-token prefill vs 0.6 s in
graph mode. The fix is the one already used by `detsoncb_ladder_cpp`: in the
`ask` phase answer `true` **only** for the `layers2save` nodes (and for
`TOKNOD`'s tensor), `false` otherwise — then all other nodes are grouped into
one subgraph launch. Guard it with an env var so `TOKNOD`/`SAVE_EMB` users are
not silently broken.

## 7. Mode B internals: the shared-memory handshake (the "detson" hook)

Everything below is mode B only (python capture / python `LadderHandler`).

**Where the hook sits.** `params.cb_eval` is handed to
`ggml_backend_sched_set_eval_callback` (`src/llama-context.cpp:1362`, API at
`ggml/src/ggml-backend.cpp:1991`). In `ggml_backend_sched_graph_compute_async`
(`ggml/src/ggml-backend.cpp:1744-1778`) the scheduler walks the nodes of each
backend split:

```c
bool need = sched->callback_eval(t, true, ud);   // "do you want this node?"
// group consecutive nodes with need == false ...
ggml_backend_graph_compute_async(split_backend, &gv);
ggml_backend_synchronize(split_backend);         // always
if (need && !sched->callback_eval(t, false, ud)) break;   // the eval phase
```

So the `ask=false` phase runs **after the node's group is computed and the
device is synchronized, and before its consumers are computed** — exactly the
window where in-place tampering is effective. There is **no re-injection op in
the graph**: the modified values are simply already in the tensor's buffer when
the downstream ops read it (residual add, next blocks, `output.weight` mul-mat).

**Out path (C++ → python).** `detson_send_tensor` (`server.cpp:65`) serializes
into `/dev/shm/ring_buffer_demo`:

```
float[100]  node name (NUL-padded ASCII)
float       ne1
float       ne0
float[]     ne3*ne2*ne1*ne0 values, converted to f32 (f16/i32/i16/i8 supported)
```

The segment is 70 M floats (280 MB, `float buffers[1][70000000]`, sized for
ubatch 16384 x 4096), created with `shm_open`+`ftruncate`+`mmap`
(`server.cpp:562-563`) at server start. Then `sem_post(/c2py_sem)` and
**`sem_wait(/py2c_sem)`**: graph evaluation is frozen until python answers
(stop-the-world). One tensor at a time, buffer reused. Constraint: a hooked
tensor must have fewer than 70 M elements (e.g. `n_tokens * n_embd < 70M`).

**In path (python → C++).** The python side (`xllamacpp.py:SharedMem`) maps the
same file and may overwrite the buffer (for the ladder: only the last row, via
`write_last_token`, at byte offset `4*(102 + (ne1-1)*ne0)`). Back in
`detsoncb_share_activs` the tensor is copied back **in place** iff

1. `shm->buffers[0][0] != 424242.0f` (not the shutdown sentinel — by default
   slot 0 holds the first name byte, so the copy-back is active), and
2. the node is the **last** entry of `detsavelayer` (i.e. the last line of
   `layers2save`); earlier entries are send-only.

Host buffers are written with `memcpy` into `t->data`; device buffers with
`ggml_backend_tensor_set` (and read with `ggml_backend_tensor_get` into
`cb_data->data`), so it works with `-ngl 99`.

**Shutdown.** On quit the server writes `424242.0f` into slot 0 and posts
`/c2py_sem` (`server.cpp:989`); python sees the sentinel, stops, and removes
`/dev/shm/sem.*`. A leftover `ring_buffer_demo` is harmless (it is
`ftruncate`d on reuse) but a leftover non-empty `layers2save` is not — see §5.

**Cost model.** With `ask=true` for every node (§6) every group is a single
node: ~500 launches + ~500 device syncs per forward pass. Python's gzip/numpy
work is negligible in comparison (2 activations per prefill, not per token).

## 8. Where the code is

| file                                 | content                                                |
| ------------------------------------ | ------------------------------------------------------ |
| `tools/server/server.cpp:555-645`    | detson block: shm/sems, `layers2save`, env selection   |
| `tools/server/server.cpp:121`        | `detsoncb_share_activs` (mode B hook)                  |
| `tools/server/server.cpp:339`        | `detsoncb_ladder_cpp` (mode C hook)                    |
| `tools/server/server.cpp:989`        | shutdown sentinel `424242.0f`                          |
| `tools/server/cppladder_ladder.h`    | `LadderCpp`: load/store/apply, hot-reload              |
| `src/llama-model.cpp:1834`           | `load_ladder_weight()` (`LADDER_BIN`)                  |
| `src/llama-model.h:640`              | `ladder_w`, `ladder_ctx`, `ladder_buf`, `ladder_layer` |
| `src/models/nemotron-h.cpp:231,328`  | in-graph ladder + `l_out-K` capture                    |
| `src/models/qwen35.cpp:221,206`      | idem for qwen35                                        |
| `tools/server/server-context.cpp:43` | `LOGITS_ALL` output limits                             |
| `xllamacpp.py`                       | shm client, `ActivsSaver`, OpenAI proxy (`/shutdown`)  |
| `README.xtof.md`                     | layman/user guide (3 modes + commands)                 |
| `luciole/b0.py:InlineServer`         | mode A+ client (`mark`/`read_rollout`, `/dev/shm`)     |

Mode A+ code lives in the **other** worktree
`/home/xtof/git/llama.cpp_inline` (branch `capture_inline`):

| file                                      | content                                   |
| ----------------------------------------- | ----------------------------------------- |
| `src/llama-context.cpp` (top)             | `capture_ubatch()` / `capture_flush()`    |
| `src/llama-graph.h`                       | `t_capture_lout`, `t_capture_norm`        |
| `src/models/nemotron-h.cpp`, `qwen35.cpp` | `ggml_set_output()` + publish the tensors |
| `src/llama-model.cpp`                     | `capture = getenv("CAPTURE_ACTIVS")`      |
| `src/CMakeLists.txt`                      | zlib linked into `libllama`               |
| `capture_inline.py`                       | `mark`, `read_rollout`, `read_triples`    |
| `capture_inline_{smoke,gate,bench}.py`    | end-to-end / numeric / overhead checks    |

## 9. Known issues / possible next steps

* **Mode-B `ask` filter** (§6): biggest single win, ~6x on capture, ~40 lines
  guarded by an env var. Would also let capture reach graph-mode prefill speed.
* **Pure-C++ capture to disk (no python)**: **done** — mode A+, in the
  `capture_inline` fork (§2). `b0.py run` uses it; `b0.py gate`/`setup` still
  exercise the mode-B python path, which is what makes the numeric
  cross-check possible. Remaining: compare `l_out-19` row-by-row between mode B
  and mode A+ on the same tokens with the same KV type (`q8_0` in both).
* **Mode-B `ask` filter** (§6) is now only worth doing if mode B is kept as a
  capture path — mode A+ supersedes it for training runs.
* **Graph-mode ladder is only wired for `nemotron_h` and `qwen35`.** Any other
  arch needs its own two-line patch (capture `cur` at `l_out-K`, add
  `ladder_w @ rms_norm(concat(...))` after `output_norm`).
* `tools/server/cppladder_server.cpp` is a stale copy of `server.cpp`; keep it
  in sync (or delete it) — `cppladder_gen.py` regenerates it from the current
  `server.cpp`.
* `LADDER_CPP` and `LADDER_BIN` are independent: setting both is legal but the
  in-graph one wins on the archs that support it (the callback would then also
  apply a second ladder — do not do it).
* Stale `/dev/shm/ring_buffer_demo` and `/dev/shm/sem.*` survive crashes;
  `xllamacpp.py` cleans the semaphores, the shm segment is `ftruncate`d on
  reuse. If a server seems deadlocked at startup, check for a leftover client.

# Enhancement: transformer-ladder
 
Enhance the ladder: it must not be any more a simple MLP, but rather a 2-layers
transformer decoder, which takes as inputs the seq of backbone token embeddings (the
ladder does not have its own embeddings matrix) and cross-attends the seq of
activations from the backbone; so, assuming layers2save=(toknods, Lmid, Llast):
- the first layer of the ladder cross-attends Lmid
- the second layer of the ladder cross-attends Llast
Of course, there is also a self-attention in each ladder layer.
Then, the output of the ladder is added as a bias at the output of the backbone, as before.
 
## Option 1: within GGML graph

This ladder shall be implemented both in C++ inside the GGML graph (for test time)
and in python to be trained on the activations captured from capture_inline.

The ladder will be implemented inside various LLM GGML graphs, so the design of
the ladder-GGML-graph should be as independent from the backbone graph as
possible so that it's relatively easy to port it into a new model.

## Option 2: black-box

(implemented in blackbox/)

The ladder is implemented in python using only an openAI-API access to the backbone LLM.
At test time:
- python asks the LLM to generate 1 token y, and captures the backbone activations at the same time
- Then, python recomputes the new token y' after injection the ladder bias
- If y=y', then we just continue to the next token
- If y!=y', then we replace the last token y from the prompt with y' and asks the backbone LLM the next token from this new prompt

The last step may naively require to recompute a full new prefix forward pass,
but may be the prefix KV-cache may be saved from the previous forward in llama.cpp?

# Implementation plan: Option 2 with capture_inline (black-box transformer ladder)

This plan implements the Option 2 prompt-rewrite decoder using the
`capture_inline` fork (mode A+) for activation capture, saving captures to disk
as the initial transport. The backend LLM is never modified: activations are
captured by `llama-server`, the 2-layer transformer ladder runs in Python, and
the corrected token is fed back only by extending/rewriting the prompt.

## 0. Key protocol insight

With llama.cpp prompt caching (`cache_prompt: true`, `--parallel 1`, one slot),
a rejected token costs **no extra backbone forward pass**. In a one-token-at-a-
time loop:

1. Send `prompt = ctx` (`ctx` is the already-accepted token-id list) with
   `n_predict = 1` and `return_tokens = true`.
2. The server reuses the cached KV for `ctx[:-1]`, decodes only the new last
   token of `ctx`, samples `y`, and `capture_inline` appends the activation row
   for that last token to the capture file.
3. Python computes the ladder bias `b` for that last position from the captured
   activation row and the ladder sequence state, then computes
   `logits_biased = (result_norm + b) @ output.weight.T` and `y' = argmax(...)`.
4. The accepted token is **always `y'`**. If `y' == y` we are in agreement with
   the plain backbone; if `y' != y` the sampled `y` was never decoded into the
   KV cache, so appending `y'` instead of `y` and sending
   `prompt = ctx + [y']` on the next request only decodes `y'` (prefix reuse),
   not the full prefix. The `y != y'` check is therefore telemetry (mismatch
   rate) / an optional sanity check, not an extra forward pass.
5. Stop when `y'` is an EOS token or `max_new_tokens` is reached. The last
   token never needs to be decoded.

Equivalently, the sequence generated this way matches greedy decoding under
the biased logits `(result_norm + b) @ output.weight.T`; Option 1 and Option 2
should agree token-for-token apart from numerical/precision near-ties. An
optional later optimisation is to request `n_predict: 0` (evaluate prompt into
cache only), skip asking the server to sample `y`, and compute `y'` entirely
in Python; only do this after the verify/compare loop works, after checking
that `capture_inline` still flushes chunks on `n_predict: 0`.

## 1. Components and proposed files

Implementation lives in `~/git/researchplm/ladder/` (canonical ladder code),
reusing/importing `capture_inline.py` from `/home/xtof/git/llama.cpp_inline`
(worktree `capture_inline`). Proposed layout:

| file                          | responsibility                                                 |
| ----------------------------- | -------------------------------------------------------------- |
| `blackbox/static_weights.py`  | one-time GGUF extraction: `token_embd.weight`, `output.weight` |
| `blackbox/ladder_model.py`    | 2-layer transformer ladder, train + incremental inference      |
| `blackbox/capture_log.py`     | incremental reader for the capture_inline disk log             |
| `blackbox/server.py`          | launch/health-check/stop inline server, `/completion` client   |
| `blackbox/generate.py`        | prompt-rewrite decoding loop, telemetry, CLI                   |
| `blackbox/train.py`           | train ladder on captured rollouts (reuse existing dataset)     |
| `blackbox/gate.py`            | numeric/alignment/prefix-cache correctness checks              |
| `blackbox/bench.py`           | wall-time/memory breakdown vs plain server                    |

### 1.1 One-time static weights

Load once per model, never per forward:

* `token_embd.weight` (input embeddings) -> ladder input lookup `E[t]`.
* `output.weight` (unembedding) -> final logits projection. If tied, fall back
  to `token_embd.weight`.
* `result_norm` from capture is already post-final-norm, so no extra norm
  weights are required for the head.
* Save a single static artifact (`.pt`/`npz`/safetensors with metadata: shapes,
  quant type, tied flag, model hash/GGUF path) so the server does not need to
  be queried and `output.weight` is not dumped during decoding.
* Extract via `gguf-py`/dequantization matching llama.cpp; keep fp32 for
  extraction, optionally store fp16/fp32/quants for runtime. Disable TF32 in
  torch and use f32 accumulation to minimise argmax disagreement with
  llama.cpp. Log top-2 logit margins on near-ties.

### 1.2 Ladder model (shared train/inference)

Two transformer decoder layers over the sequence of backbone token embeddings
(no ladder embedding matrix of its own):

* Input: `x_i = token_embd[token_i]` with shape `(n_seq, n_embd)`.
* Layer 1: pre-norm causal self-attention, then pre-norm causal cross-attention
  whose keys/values come from a projection of `l_out-19` rows (Lmid), then
  pre-norm MLP; residuals throughout.
* Layer 2: same, but cross-attention keys/values come from a projection of
  `result_norm` rows (Llast).
* Cross-attention is causal over backbone positions (`j <= i`) so train-time
  full-sequence and decode-time incremental computation agree. Self-attention
  is causal. Positional encoding (RoPE or configurable) is part of the ladder
  config and independent of the backbone graph. Use RMSNorm + SwiGLU/GELU MLP;
  keep `d_model`, `n_heads`, `d_ff`, `layer_index` configurable.
* Output head is a linear projection to `n_embd`, **zero-initialised**, giving
  bias `b_i`; the biased hidden state is `result_norm_i + b_i`. Zero init
  makes the untrained ladder reproduce the plain backbone exactly (useful gate).
* Inference state: per-layer self-attention K/V cache and cross-attention K/V
  caches (projected from activation rows) maintained as rows arrive; support a
  batched prefill (prompt rows) and one-row incremental decode. Unit-test
  incremental-vs-full equality on random inputs/caches before using it.
* Node names/config: capture `l_out-19` (or configured `LADDER_LAYER`) and
  `result_norm`; capture names must match `layers2save` names used by
  `capture_inline` (`Lmid = l_out-19`, `Llast = result_norm`).

### 1.3 Server manager (`server.py`)

Launch the inline server from a dedicated run directory:

* Binary: `/home/xtof/git/llama.cpp_inline/build_inline/bin/llama-server`.
* Flags: `-m MODEL.gguf -ngl 99 -c <ctx> --port <port> --no-webui
  --no-warmup --parallel 1`; keep the default f16 KV type (do not mix with
  mode-B q8_0 captures).
* Env: `DETSON_OFF=1`, `CAPTURE_ACTIVS=<abs run dir>/activs.bin`; no
  `LADDER_BIN`/`LADDER_CPP` in this mode.
* CWD: dedicated empty dir with an empty/absent `layers2save` (never stale
  non-empty). Ensure unique port; wait on `/health`; kill/cleanup on exit.
* Truncate `CAPTURE_ACTIVS` per rollout/session; keep appending within a
  rollout so Python can read only new bytes via a saved byte offset.
* All requests go through llama-server `/completion` (not chat completions)
  using `prompt` as a raw JSON **array of token IDs** (supported by
  `tokenize_mixed`/`tokenize_input_prompts`), `n_predict: 1`,
  `return_tokens: true`, `cache_prompt: true`, greedy sampling only
  (`temperature: 0`, top-k 1 / greedy, no penalties/dry/mirostat), `stream:
  false`. Tokenize the rendered chat template once via `/tokenize` (or Python
  tokenizer) and keep the exact token IDs; do not re-tokenise concatenated
  strings, which could shift token boundaries and break prefix reuse.
* Verify prefix-cache reuse from response timings: after initial prefill, each
  request should report `prompt_n == 1` / `cache_n == len(ctx) - 1` for the new
  token. On a cache miss/re-prefill, detect it, read/reconcile all captured
  rows (or rebuild ladder state for the affected prefix), and log a warning;
  never silently desynchronise ladder positions from KV positions.

### 1.4 Incremental capture reader (`capture_log.py`)

Reuse the capture_inline disk framing (gzip stored-deflate chunks):
`inp_tokens (1,n)`, `l_out-19 (n,n_embd)`, `result_norm (n,n_embd)` per
ubatch. Important details:

* `mark()` returns the current file byte offset; `read_since(off)` parses only
  complete chunks appended after `off` and returns `(token_ids, lmid_rows,
  llast_rows, new_off)`, polling/waiting briefly if the file write is still in
  flight.
* Read `inp_tokens` to identify dummy/warmup ubatches and verify alignment
  against the expected prompt suffix; do not rely on assuming the first triple
  is the prompt (llama-server may decode dummy tokens and split ubatches).
* Initial prefill can produce the whole prompt as several ubatches; collect
  rows in order, verify concatenated token IDs equal the prompt, and feed the
  full sequence to the ladder prefill. Subsequent incremental requests should
  append exactly one row matching the newly decoded token; tolerate and log
  any extra chunks rather than silently misaligning positions.
* Disk growth: one rollout with prompt N and output M writes approximately
  `2 * (N + M) * n_embd * 4` bytes (e.g. ~268 MB at 8k tokens, 4096 embd).
  Truncate between rollouts; optionally swap to a `/dev/shm` raw ring buffer
  later (not required now).

### 1.5 Generate loop (`generate.py`)

Pseudocode:

```text
tokens = tokenize(chat_template(prompt))          # or caller-provided ids
reset_server_capture(tokens)                       # truncate file, reset KV/ladder
# Initial request prefills prompt and samples y1; capture has prompt rows
rows = request_and_capture(ctx=tokens)             # checks prompt/cache stats
ladder.reset_from_prefill(tokens, rows)
for step in range(max_new_tokens):
    # rows[-1] is the activation row of the last token in ctx (predicts next)
    y = response_token                               # sampled by server (telemetry)
    b = ladder.bias_last()                           # incremental forward
    y_prime = argmax((last_result_norm + b) @ output_weight.T)
    record_mismatch(y != y_prime, margins, timings)
    out_token = y_prime
    ctx.append(out_token)
    if out_token == eos_token: break
    if len(ctx) >= max_ctx: handle_overflow()
    resp, new_rows = request_and_capture(ctx)
    ladder.append_token(out_token, new_rows)         # embed + cross-attn append
    assert new_rows matches [out_token] and prefix-cache stats
```

* `request_and_capture` sends `prompt=ctx` with one-token prediction and reads
  the new capture bytes; the request that produces `y` for the *next* position
  also decodes the token appended in the previous step. Track the loop indices
  carefully so the activation row corresponds to the position that predicts
  the sampled token.
* Handle EOS correctly: stop only when the **chosen** token `y'` equals the
  model EOS id (e.g. `<|im_end|>` = 261 for Luciole where applicable); never
  put `<|im_end|>` in a stop-string list (see AGENTS §2/A+ rules); add a
  runaway guard and a max-token cap. Detokenize accepted token IDs at the end
  (or via server `/detokenize`) rather than comparing text fragments.
* Context limit: when the server starts shifting/truncating KV, stop cleanly or
  apply the same window (`n_keep`/prefix truncation) to the ladder state;
  simplest first version aborts/logs when `len(ctx)` approaches `n_ctx`.
* Telemetry per step: token id, accepted token id, mismatch flag, top-2 logit
  margin, server timings (`prompt_n`, `cache_n`, prefill/decode ms), capture
  read bytes/ms, ladder forward ms, head matmul ms, total wall ms, mismatch
  count/rate. Write JSONL trace optionally.

## 2. Training pipeline

* Continue to capture training rollouts with `capture_inline` (mode A+) on
  disk; reuse the existing framing/readers (`capture_inline.read_triples` /
  `ChunkReader` / `ladder/train.py` dataset code) so train and inference share
  the exact `tokens`, `l_out-19`, `result_norm`, targets representation.
* Replace the old MLP ladder module in `train.py` with the new
  `ladder_model.py` transformer decoder; teacher-force full sequences with
  causal masks; add bias `b_i` to `result_norm_i` for all positions and
  compute the loss consistent with the existing ladder objective (keep the
  same target/logit loss as the current ladder training scripts; add a CE /
  margin loss over `(result_norm + b) @ output.weight.T` if that is the
  existing objective).
* Train with the static `token_embd.weight` lookup (frozen) and frozen backbone
  captures; save checkpoints containing model config (`n_layers=2`, heads,
  `d_model`, `d_ff`, node names, positional config), optimizer state optional,
  and the exact tokenizer/model metadata needed at inference.
* Evaluate on held-out captured rollouts: target accuracy/logloss, average
  top-1/top-2 margin, and **mismatch rate** `r = P(argmax_biased != argmax_plain)`
  per position. Track mismatch rate by position (prompt vs generated) because
  it is the key diagnostic for Option 2 and for any future speculative
  multi-token batching. Verify zero-init checkpoint gives mismatch rate 0 and
  bit-identical argmax to plain server on gate prompts.

## 3. Correctness gates and tests

| gate                        | check                                                                                                                                                   |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| incremental == full ladder  | one-row incremental forward matches batched full-sequence forward within fp32 tolerance                                                                  |
| zero-bias head gate         | with ladder bias forced to 0, Python argmax(no bias) == server sampled greedy token on N prompts; compare top-1/logit margins with tolerance like capture_inline_gate (max diff ~1e-3 GPU, ~5e-3 CPU) |
| capture alignment           | captured token IDs rows match prompt/decoded tokens exactly; shapes are `(n, n_embd)`; f16/i32 conversion handled by existing capture format              |
| prefix-cache reuse          | after prefill, every step has `prompt_n == 1`, `cache_n == len(ctx)-1`; capture has exactly one new row for the appended token; on mismatch, next request decodes `y'` only |
| forced-mismatch repair      | synthetic ladder bias forcing `y' != y` for several steps produces the same token stream as a Python biased-logits reference; server never sees discarded `y` in KV/prompt |
| end-to-end smoke            | server launch/health/cleanup, EOS stop, max tokens, context-limit handling, no stale `layers2save`, no hang, empty stdout/stderr surprises               |
| Option1/Option2 equivalence | later, export same ladder weights to C++ in-graph format; compare greedy streams on identical prompts/KV type (f16) and log near-tie divergences only      |

## 4. Benchmarks and acceptance criteria

Measure on the same box/model/settings as AGENTS §6 (Titan X, 8B Q4_K_M,
f16 KV, greedy):

| scenario                           | expected cost / measurement target                                                              |
| ---------------------------------- | ------------------------------------------------------------------------------------------------ |
| plain graph server baseline        | ~24.6 ms/token decode, ~2.86 ms/token prefill                                                   |
| Option 2, zero-bias ladder (`r=0`) | backbone decode + HTTP/serialization + capture read + ladder/head Python ms                     |
| Option 2, trained ladder           | same backbone forward count as baseline; mismatch changes token stream only                     |
| breakdown per token                | server `timings.prompt_n/cache_n`, HTTP RTT, capture read/parse, ladder fwd, head matmul/argmax  |
| memory/VRAM/disk                   | server + Python torch head/embeddings/ladder + capture file size per rollout                    |

Expected overhead is dominated by HTTP round-trip and Python ladder + full-vocab
head matmul, not by capture disk I/O (capture_inline measured +3.1% prefill,
+0.4% decode). On GPU-resident head/ladder aim for roughly 1.1–1.5× plain
server wall time (more if Python runs on CPU: CPU full head read can be tens
of ms/token); log actual numbers. Acceptance: correctness gates pass, no
extra backbone decode per mismatch, zero-bias gate matches greedy, and
end-to-end overhead is measured and reported.

## 5. Risks / open points to watch

* **Numerical mismatch of Python head vs llama.cpp quantised head**: keep the
  dequantization identical, f32 accumulation, disable TF32; monitor top-2
  margins and near-tie flips; document tolerance in gate.
* **VRAM pressure**: `output.weight` fp16 (~1 GB at 128k×4096) plus server
  Q4_K_M weights/KV on one GPU can be tight on Titan X; keep token embeddings on
  CPU (row gather is cheap), consider quantized/fused head matmul or a second
  GPU; measure before choosing.
* **Prefix cache invalidation**: `--parallel 1`, same slot, exact token-ID
  prompts and `cache_prompt` are mandatory; any server-side slot switch or
  context shift must be detected from `timings`/captured tokens and handled by
  rebuilding ladder state, not silently accepted.
* **Single-slot serialisation**: only one request at a time; do not run
  parallel rollouts against one slot (would interleave prefix caches/captures).
* **Capture file ordering/visibility**: keep `mark()` byte offsets and parse
  only complete gzip chunks; handle dummy tokens/ubatch splits as in
  `capture_inline.read_rollout`; polling timeout if server crashes.
* **Disk vs RAM**: keep disk for now per current decision; easy later upgrade
  is a non-blocking raw-f32 shared-memory ring buffer, removing gzip framing
  and file copies.
* **Stochastic sampling**: greedy/temp 0 only in this plan; stochastic
  rejection sampling would need probability-ratio coupling and is out of
  scope for the first implementation.


---

# Option 2 status (2026-12-24): implemented, gated, measured

Everything in the plan above exists and runs. `blackbox/` (this repo, root of
the package) is the Python side; `blackbox/adastra/` holds the cluster runners.

| file                            | what                                                                      |
| ------------------------------- | ------------------------------------------------------------------------- |
| `blackbox/static_weights.py`    | GGUF → `token_embd`/`output` extraction (dequant to f16/f32, npz cache); **handles split GGUFs** (`*-NNNNN-of-NNNNN.gguf`: gguf-py has no split support, but every part is a valid GGUF carrying the shared metadata, so tensors are looked up part by part) and 4-D `ne` shapes |
| `blackbox/ladder_model.py`      | the 2-layer transformer ladder (causal self-attn + causal cross-attn on `l_out-K` then `result_norm`, RoPE, SwiGLU, zero-init output head → bias `b`), numpy **and** torch backends, incremental + full-prefill inference |
| `blackbox/capture_log.py`       | incremental reader of the `CAPTURE_ACTIVS` framing (`mark`/`read_since`)   |
| `blackbox/server.py`            | `InlineServer`: run dir with empty `layers2save`, `DETSON_OFF=1 CAPTURE_ACTIVS=… LOGITS_ALL=1`, `/completion` with **token-id array** prompts, `capture_ms`/`http_ms` telemetry |
| `blackbox/generate.py`          | `decode_prompt_rewrite()`: the Option-2 loop (accepted token = ladder-biased argmax, `prompt_n == 1` asserted at every step) |
| `blackbox/train.py`             | teacher-forced training of the ladder on captured rollouts + `evaluate_ladder` (accuracy, logloss, margin, **mismatch rate**) |
| `blackbox/gate.py`              | `--unit`: 5 numpy + 7 torch gates (incremental == full, zero-init == plain backbone, cache-miss repair, …) |
| `blackbox/bench.py`             | `benchmark_plain`: the plain backbone loop baseline (same HTTP path, no ladder) |
| `blackbox/adastra/run_ladder_adastra.py` | stage runner (`static capture server plain train decode xp`); `xp` = **one server for all stages** |

## Measured (same 6 sentences / 45–54 next-token positions, train = test by design)

| backbone / box                  | vanilla | ladder | Option 2 | backbone tok | Option 2 tok |
| ------------------------------- | ------- | ------ | -------- | ------------ |--------------|
| qwen2.5-0.5b q5_k_m, laptop CPU | 44.4 %  | 100 %  | 100 %    | —            | 91.9 ms      |
| Qwen3.5-9B Q4_K_M, lully 16c    | 59.3 %  | 100 %  | 100 %    | 294 ms       | 329 ms       |
| Qwen3.5-9B, adastra 1× MI250X   | 59.3 %  | 100 %  | 100 %    | 18.1 ms      | 27.4 ms      |
| NemoChonk-95B-A7B UD-Q4_K_XL, 1× MI250X | 40.0 % | 100 % | 100 % | 24.3 ms     | 32.2 ms      |

Per token on the GPU runs: head matmul 3.9–5.4 ms, ladder 4.0 ms, capture read
0.25 ms, HTTP 17.8–24.3 ms. With the head on CPU the same loop costs
150–160 ms/token (NumPy full-vocab matmul 98–118 ms) — the head, not the
capture, is the Option-2 cost. `prompt_n == 1` at every generated step:
a rejected token never costs an extra backbone forward.

## Gotchas learned while making it work (not in the plan)

* **`LOGITS_ALL` does not exist in newer llama.cpp** (adastra's `llama_new`):
  the equivalent is `cparams.n_outputs_max`, which defaults to `n_batch` — so
  full-row capture works there without the env var. It is still required with
  this checkout's server. Harmless to set in both cases.
* **A capture tensor must be *in the graph***: `llm_graph_result::set_outputs()`
  calls `ggml_set_output()` on `t_capture_lout`/`t_capture_norm`, but if no op
  consumes such a tensor it was never `ggml_build_forward_expand()`ed, is absent
  from `gf->nodes`, gets no scheduler buffer and
  `ggml_backend_sched_get_tensor_backend()` returns `NULL` → the capture
  silently writes nothing (`capture: tensor has no backend`). This bit
  `nemochonk` (neither capture tensor has a consumer); the `qwen35` /
  `nemotron-h` / `qwen2` hooks are now hardened with `ggml_build_forward_expand`
  too. Patch + diagnosis: `blackbox/adastra/nemochonk_capture.patch`,
  `blackbox/adastra/dbg_capture.py` (one-request smoke test, `CAPTURE_PROF=1`).
* **Arch hooks present in this checkout**: `nemotron-h`, `qwen35`, `qwen2`.
  `nemochonk` (not in this base) is patched only in adastra's `$BASE/llama_new`.
* **For 50 GB models the server load dominates**: 53 GB from Lustre cold =
  477–504 s per `llama-server` start (the 9 B takes 8 s). Use the composite
  `xp` stage / one long-lived `InlineServer` per job.
* Adastra Slurm (SHARED mode): the **memory** request also scales the GPU count
  (`--mem=100G` ⇒ charged 4 GPUs). For exactly one MI250X package:
  `-C MI250 -N 1 --gres=gpu:1 -c 8 --threads-per-core=1 --mem=30G`.

Work plan:

All of the following TODOs must be run on Adastra!

- [x] TODO1: eval mistral5-nano on the tasks multi_turn and irrelevance from https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard (you'll need to download BFCL on Adastra; mistra5-nano has already been downloaded on adastra in a previous Pi session in this dir
- [ ] TODO2: implement 100 procedural environments that ressemble the BFCL
  tasks to train a ladder; they must be hard enough so that our LLM can learn
  something but easy enough so that our LLM can still generate a correct trajectory from time to time.
  (20/100 done: `blackbox/environments/` with registry, native/JSON/XML
  rendering, validation and `selftest`; RL runner `blackbox/rl_environments.py`
  + Adastra `blackbox/adastra/rl_envs_adastra.py` / `rl_envs.sh`, first
  10-env job `6439594` completed 2026-12-26; 10 new very-long-context
  environments in `environments/long_context.py` with two padded tool outputs
  each (~12-15k tokens/episode), `max_len=8192` default + SDPA/chunked eval;
  20-env capture/train jobs `6442387`/`6442674` completed: 168,059 tokens,
  final val loss 0.4144 acc 0.838 (best 0.3999/0.887 at step200),
  artifacts under `$XP/data/rl_envs_long/`.)
  Suggestions of tasks: Give the model an incomplete user prompt (e.g., "Book a
flight to Paris" without a date) so it learns to ask the user for required
arguments instead of hallucinating default values; Omit a required tool at Turn
1 and inject it dynamically mid-conversation after the model explains what
capability it lacks; Pad tool outputs (like large JSON payloads, search dumps,
or file reads) with irrelevant noise so the model learns to extract exact IDs
and parameters across long context windows; Train with varied system prompt
templates, native tool-calling tokens, and raw JSON/XML prompt-based formatting
so performance does not collapse when prompt wrappers change.
- [ ] TODO3: train a ladder on top of mistral5-nano using the above blackbox approach (option 2)
- [x] TODO4: eval the ladder on BFCL for comparison (lr=1e-5 short-env ladder on Bshort: 40.0% multi-turn, 80.0% irrelevance, 32/60=53.33% total vs plain 62.5%/75.0%/40/60=66.67%; rerun with 8192-window 20-env long-context ladder step300 job 6443068: 57.5% multi-turn, 75.0% irrelevance, 38/60=63.33% total, long_context recovered 0%->60.0%; `blackbox/adastra/README.md`)

---

# BFCL Bshort subset (Mistral5-Nano eval)

**Bshort** is the canonical fast BFCL V4 eval subset: **60 entries**,
deterministic stratified random sample (seed `20261225`), designed to take
**~30 min on 1× MI250X** including ~8 min model load.

| category                  | Bshort count | source pool |
| ------------------------- | -----------: | ----------: |
| `irrelevance`             |           20 |         240 |
| `multi_turn_base`         |           10 |         200 |
| `multi_turn_miss_func`    |           10 |         200 |
| `multi_turn_miss_param`   |           10 |         200 |
| `multi_turn_long_context` |           10 |         187 |
| **Total**                 |       **60** |       1,040 |

The `multi_turn_long_context` pool excludes the 13 entries known to exceed
32,768 tokens/slot, so Bshort runs with the standard 4 × 32k-context setup
with no separate 131k single-slot repair.

## Definition and launcher files

| what                  | repo path                                 | Adastra path (`/lus/home/CT10/cad18201/ccerisara/...`) |
| --------------------- | ----------------------------------------- | ------------------------------------------------------ |
| exact Bshort ID list  | `blackbox/adastra/bfcl_subset_30min.json` | `bfcl/bfcl_subset_30min.json`                          |
| Slurm runner          | `blackbox/adastra/bfcl_subset30.sh`       | `bfcl/bfcl_subset30.sh`                                |
| BFCL server/driver    | `blackbox/adastra/bfcl_eval_adastra.py`   | `bfcl/bfcl_eval_adastra.py`                            |
| Full-run etc. results | `blackbox/adastra/README.md`              | `bfcl/project_mistral5/score/`                         |

## How to run Bshort

```bash
~/piadastra/bin/adastra-run 'sbatch /lus/home/CT10/cad18201/ccerisara/bfcl/bfcl_subset30.sh'
```

- Model: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (split GGUF at
  `/lus/home/CT10/cad18201/ccerisara/ggufs/...-00001-of-00002.gguf`).
- BFCL config: `mistral5-nano-FC` (already registered in the Adastra BFCL
  checkout/venv), server `llama-server --jinja`, 4 slots × 32k context
  (`--ctx 131072 --parallel 4`), `--num-threads 4`, `--predict 2048`.
- Fresh project root: `.../bfcl/project_mistral5_subset30`; generates with
  `--run-ids` and evaluates with `--partial-eval`.
- Expected runtime: ~20 min multi-turn generation + ~1 min irrelevance +
  ~8 min model load + ~25 s scoring ≈ **29–30 min**.

## Recompute Bshort score from an existing full run (no model rerun)

BFCL `*_score.json` files are JSONL:
- line 1 = `{accuracy, correct_count, total_count}` summary;
- each remaining line = one failed entry (has `id`).

For each category, `subset_accuracy = (# selected IDs not in the failed-ID
set) / (# selected IDs)`. Existing full-run reference scores and the Bshort
baseline accuracy table live in `blackbox/adastra/README.md`:

- **Bshort**: multi-turn **62.5 %** (25/40), irrelevance **75.0 %** (15/20),
  all 60 entries **66.67 %** (40/60).
- **Full set**: multi-turn **54.75 %**; base 63.00 %, miss_func 54.00 %,
  miss_param 46.00 %, long_context 56.00 %, irrelevance 83.33 %.

