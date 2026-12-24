#!/usr/bin/env python3
"""capture_inline_bench.py -- measure what mode A+ (`CAPTURE_ACTIVS`) costs.

Runs the same greedy request twice on the same server build -- once with the
capture off, once on -- and reports the server's own prompt-eval and eval
timings plus the wall-clock, so the overhead of the in-graph dump can be read
directly. Also prints the size of the file written.

    python3 capture_inline_bench.py --ngl 99 --prompt-tokens 800 --n-predict 128
"""
import argparse
import os
import re
import subprocess
import tempfile
import time

import requests

import capture_inline as ci

ROOT   = os.path.dirname(os.path.abspath(__file__))
SERVER = os.environ.get("LLAMA_SERVER", os.path.join(ROOT, "build", "bin", "llama-server"))
MODEL  = "/home/xtof/ggufs/Luciole-8B-Instruct-1.1-Q4_K_M.gguf"
PORT   = 8094

FILLER = ("The quick brown fox jumps over the lazy dog while the committee "
          "debates the annual budget of the regional transport authority. ")

TIMING = re.compile(r"task \d+ \|\s*(prompt eval time|eval time) =\s*([\d.]+) ms "
                    r"/\s*(\d+) tokens")


def make_prompt(n_tokens):
    head = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nSummarize the following notes.\n")
    body = FILLER * max(1, n_tokens // 20)
    return head + body + "<|im_end|>\n<|im_start|>assistant\n"


def run(capture, prompt, n_predict, ngl, nrep):
    tmpdir = tempfile.mkdtemp(prefix="cap_bench_", dir=os.environ.get("BENCH_DIR"))
    activs = os.path.join(tmpdir, "activs.bin")
    open(activs, "wb").close()
    open(os.path.join(ROOT, "layers2save"), "w").close()
    env = dict(os.environ, DETSON_OFF="1")
    if capture:
        env["CAPTURE_ACTIVS"] = activs
    log = os.path.join(tmpdir, "server.log")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-ngl", str(ngl), "-c", "4096",
         "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
         "--port", str(PORT), "--no-warmup", "--no-ui"],
        cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    url = "http://127.0.0.1:%d" % PORT
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            try:
                if requests.get(url + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        walls = []
        for _ in range(nrep):
            off = ci.mark(activs)
            t0 = time.time()
            j = requests.post(url + "/completion", json={
                "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                "cache_prompt": False, "return_tokens": True,
                "stop": ["<|im_start|>"], "seed": -1}, timeout=1800).json()
            walls.append(time.time() - t0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    txt = open(log).read()
    pre = [(float(ms), int(n)) for kind, ms, n in TIMING.findall(txt) if kind == "prompt eval time"]
    ev  = [(float(ms), int(n)) for kind, ms, n in TIMING.findall(txt) if kind == "eval time"]
    return {"wall": walls[-1], "walls": walls, "tokens": len(j.get("tokens", [])),
            "pre": pre, "ev": ev,
            "size": os.path.getsize(activs) if capture else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ngl", type=int, default=int(os.environ.get("NGL", "99")))
    ap.add_argument("--prompt-tokens", type=int, default=800)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    prompt = make_prompt(args.prompt_tokens)

    res = {}
    for capture in (False, True):
        r = run(capture, prompt, args.n_predict, args.ngl, args.repeat)
        res[capture] = r
        name = "capture ON " if capture else "capture OFF"
        print("%s: wall %s" % (name, " ".join("%.1fs" % w for w in r["walls"])))
        for k, (ms, n) in enumerate(r["pre"]):
            print("   prefill #%d: %7.2f ms / %4d tok (%.1f tok/s)" % (k, ms, n, n / (ms / 1000)))
        for k, (ms, n) in enumerate(r["ev"]):
            print("   decode  #%d: %7.2f ms / %4d tok (%.1f tok/s)" % (k, ms, n, n / (ms / 1000)))
        print("   %d tokens returned, file %.1f MB" % (r["tokens"], r["size"] / 1e6))

    a, b = res[False], res[True]
    print("\noverhead (last request of each run):")
    if a["pre"] and b["pre"]:
        print("   prefill %+.1f%%" % (100 * (b["pre"][-1][0] / a["pre"][-1][0] - 1)))
    if a["ev"] and b["ev"]:
        print("   decode  %+.1f%%" % (100 * (b["ev"][-1][0] / a["ev"][-1][0] - 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
