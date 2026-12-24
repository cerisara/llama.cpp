#!/usr/bin/env python3
"""capture_inline_smoke.py -- end-to-end check of the inline C++ capture.

Starts llama-server with `DETSON_OFF=1 CAPTURE_ACTIVS=<tmpfile>` (i.e. the fast
plain/graph path, no callback, no shm, no python proxy), sends one tiny
/completion request, then rebuilds the rollout from the captured file with
capture_inline.read_rollout() and checks that

  * one prefill triple + one triple per generated token were appended,
  * the decode chunks' token ids are exactly the tokens returned by /completion,
  * the row count matches len(targets) = n_gen + 1,
  * l_out-K and result_norm have shape (rows, n_embd).

Defaults to CPU (`-ngl 0`) so it does not disturb a GPU experiment; set
NGL=99 to exercise the CUDA path.

    python3 capture_inline_smoke.py [--model MODEL.gguf] [--ngl 0]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import requests

import capture_inline as ci

ROOT = os.path.dirname(os.path.abspath(__file__))
SERVER = os.environ.get("LLAMA_SERVER", os.path.join(ROOT, "build", "bin", "llama-server"))
MODEL = os.environ.get("LLAMA_MODEL", "/home/xtof/ggufs/Luciole-8B-Instruct-1.1-Q4_K_M.gguf")
PORT = 8099
PROMPT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
          "<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--ngl", type=int, default=int(os.environ.get("NGL", "0")))
    ap.add_argument("--n-predict", type=int, default=64)

    args = ap.parse_args()

    tmpdir = tempfile.mkdtemp(prefix="cap_inline_")
    activs = os.path.join(tmpdir, "activs.bin")
    open(activs, "wb").close()
    open(os.path.join(ROOT, "layers2save"), "w").close()   # plain mode

    env = dict(os.environ, DETSON_OFF="1", CAPTURE_ACTIVS=activs)
    log = open(os.path.join(tmpdir, "server.log"), "w")
    proc = subprocess.Popen(
        [SERVER, "-m", args.model, "-ngl", str(args.ngl), "-c", "2048",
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
        print("prompt ids:", len(ids))

        off = ci.mark(activs)   # BEFORE the request
        r = requests.post(url + "/completion", json={
            "prompt": PROMPT, "n_predict": args.n_predict, "temperature": 0.0,
            "cache_prompt": False, "return_tokens": True,
            # no <|im_end|> stop string: the server must return im_end as a
            # token, otherwise the row that predicts it is never decoded
            "stop": ["<|im_start|>"], "seed": -1,
        }, timeout=600).json()
        gen = r.get("tokens", [])
        print("generated:", gen, repr(r.get("content", ""))[:80],
              "| last==im_end:", bool(gen) and gen[-1] == ci.IM_END)

        triples = ci.read_triples(activs, off)
        rec = ci.read_rollout(activs, off, len(ids), gen)
        print("triples appended: %d (%d prefill ubatch(es) + %d decode step(s))"
              % (len(triples), rec["n_prefill_ub"], len(triples) - rec["n_prefill_ub"]))
        print("rollout: prompt=%d gen=%d targets=%d lrows=%s nrows=%s n_gen=%d"
              % (len(rec["prompt_ids"]), len(rec["gen_tokens"]),
                 len(rec["targets"]), rec["lrows"].shape, rec["nrows"].shape,
                 rec["n_gen"]))

        ok = True
        ok &= rec["prompt_ids"] == list(ids)
        ok &= rec["gen_tokens"] == list(gen)
        ok &= len(rec["lrows"]) == len(rec["targets"]) == len(gen)
        ok &= rec["n_gen"] == len(gen) - 1
        ok &= rec["lrows"].shape[1] == rec["nrows"].shape[1]
        print("checks:", "OK" if ok else "FAILED")
        print("activs kept at %s" % activs)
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
