#!/usr/bin/env python3
"""capture_inline_gate.py -- numeric check of the inline C++ capture.

Replicates `b0.py:phase_gate()` GATE(1) without the python capture server: it
starts llama-server with `CAPTURE_ACTIVS`, asks for one short greedy completion
with `n_probs=1`, rebuilds the rollout with `capture_inline.read_rollout()` and
checks that

    torch log_softmax(wemb @ q8(result_norm)) [at the captured targets]
      ==  llama.cpp's own logprobs of the generated tokens

If the two agree (max |diff| ~ a few 1e-3, and argmax == sampled token), then
`result_norm` (and by construction `l_out-19`, captured in the same ubatch) is
the right tensor, read at the right position -- i.e. the file is numerically
equivalent to what the python `xllamacpp.py` path wrote.

Uses the unembedding file of the running experiment (read-only).

    python3 capture_inline_gate.py [--ngl 0] [--n-predict 24]
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import requests
import torch
import torch.nn.functional as F

import capture_inline as ci

ROOT     = os.path.dirname(os.path.abspath(__file__))
SERVER   = os.environ.get("LLAMA_SERVER", os.path.join(ROOT, "build", "bin", "llama-server"))
MODEL    = "/home/xtof/ggufs/Luciole-8B-Instruct-1.1-Q4_K_M.gguf"
LUCIOLE  = "/home/xtof/git/researchplm/luciole"
WEMB     = os.path.join(LUCIOLE, "wemb_exact_luciole.bin")
WEMB_DIM = os.path.join(LUCIOLE, "wemb_exact_luciole.dims")
HIDDEN   = 4096
PORT     = 8095
PROMPT   = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
            "<|im_start|>assistant\n")


def load_wemb():
    dims = [int(x) for x in open(WEMB_DIM).read().split()]
    ne1, ne0 = dims[0], dims[1]
    w = np.fromfile(WEMB, dtype=np.float32)
    assert w.size == ne1 * ne0 and ne0 == HIDDEN, (w.size, ne1, ne0)
    return torch.tensor(w.reshape(ne1, ne0))


def quantize_q8_0_st(y):
    shp = y.shape
    xb = y.reshape(-1, shp[-1] // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = torch.where(amax == 0, torch.ones_like(amax), amax / 127.0)
    q = torch.round(xb / d)
    return y + ((q * d).reshape(shp) - y).detach()


def torch_lp(wemb, rec):
    x = np.concatenate([rec["lrows"], rec["nrows"]], axis=1).astype(np.float32)
    with torch.no_grad():
        y = quantize_q8_0_st(torch.tensor(x[:, HIDDEN:]))
        lp = F.log_softmax(y @ wemb.T, dim=-1)
        t = torch.tensor(rec["targets"], dtype=torch.long)
        return lp[torch.arange(len(t)), t].numpy(), lp.argmax(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngl", type=int, default=int(os.environ.get("NGL", "0")))
    ap.add_argument("--n-predict", type=int, default=24)
    args = ap.parse_args()

    torch.set_num_threads(4)

    tmpdir = tempfile.mkdtemp(prefix="cap_gate_")
    activs = os.path.join(tmpdir, "activs.bin")
    open(activs, "wb").close()
    open(os.path.join(ROOT, "layers2save"), "w").close()

    env = dict(os.environ, DETSON_OFF="1", CAPTURE_ACTIVS=activs)
    log = open(os.path.join(tmpdir, "server.log"), "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-ngl", str(args.ngl), "-c", "4096",
         "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
         "--port", str(PORT), "--no-warmup", "--no-ui"],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    url = "http://127.0.0.1:%d" % PORT
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if proc.poll() is not None:
                raise RuntimeError("server died, see %s" % log.name)
            time.sleep(1)
        else:
            raise RuntimeError("server did not come up, see %s" % log.name)
        print("server up in %.0fs (ngl=%d)" % (time.time() - t0, args.ngl))

        ids = requests.post(url + "/tokenize",
                            json={"content": PROMPT, "parse_special": True},
                            timeout=60).json()["tokens"]
        off = ci.mark(activs)
        j = requests.post(url + "/completion", json={
            "prompt": PROMPT, "n_predict": args.n_predict, "temperature": 0.0,
            "cache_prompt": False, "return_tokens": True, "n_probs": 1,
            "stop": ["<|im_start|>"], "seed": -1,
        }, timeout=600).json()
        gen  = j["tokens"]
        lps  = np.asarray([p["logprob"] for p in j.get("completion_probabilities", [])])
        rec  = ci.read_rollout(activs, off, len(ids), gen)
        print("prompt=%d gen=%d rows=%d (prefill ubatches: %d, last==im_end: %s)"
              % (len(ids), len(gen), len(rec["lrows"]), rec["n_prefill_ub"],
                 gen[-1] == ci.IM_END))

        wemb = load_wemb()
        tl, am = torch_lp(wemb, rec)
        n = min(len(lps), len(tl))
        d = np.abs(tl[:n] - lps[:n])
        print("torch  logprobs:", np.round(tl[:6], 4))
        print("llama  logprobs:", np.round(lps[:6], 4))
        print("argmax == sampled token: %d/%d" % (int((am[:n] == np.asarray(gen[:n])).sum()), n))
        print("max |torch - llama| = %.2e   mean = %.2e   (GATE(1) expects ~5e-3)"
              % (d.max(), d.mean()))
        ok = d.max() < 1e-2 and int((am[:n] == np.asarray(gen[:n])).sum()) == n
        print("gate:", "OK" if ok else "FAILED", "| activs:", activs)
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    sys.exit(main())
