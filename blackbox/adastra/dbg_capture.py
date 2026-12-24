#!/usr/bin/env python3
"""Debug why CAPTURE_ACTIVS yields 0 chunks for the nemochonk arch.

Starts the patched llama-server with CAPTURE_PROF=1, sends one completion, and
reports the activs.bin size, the first gzip chunks and the server's capture
debug lines.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from blackbox.server import InlineServer  # noqa: E402
from blackbox import capture_log  # noqa: E402

MODEL = os.environ["BB_MODEL"]
BIN = os.environ["BB_BIN"]


def main():
    env = {"CAPTURE_PROF": "1"}
    srv = InlineServer(model=MODEL, server_bin=BIN, ngl=999, ctx=1024,
                       n_threads=8, env=env, health_timeout=2400,
                       request_timeout=900, cleanup=False)
    import time
    t0 = time.time()
    srv.start()
    print("server up in %.1f s at %s" % (time.time() - t0, srv.run_dir), flush=True)
    try:
        toks = srv.tokenize("France's capital city is", parse_special=True)
        print("prompt tokens:", toks, flush=True)
        r = srv.completion(toks, n_predict=4, cache_prompt=False, timeout=600)
        print("resp tokens:", r.get("tokens"), "timings:", r.get("timings"), flush=True)
        print("activs.bin size:", os.path.getsize(srv.activs_path), flush=True)
        try:
            b = srv.read_capture(0, min_rows=1, timeout=5.0)
            print("capture batch: tokens=%s lmid=%s llast=%s" %
                  (b.tokens.shape, b.lmid.shape, b.llast.shape), flush=True)
            if b.lmid.size:
                print("lmid[0][:4]", b.lmid[0][:4], flush=True)
        except Exception as exc:
            print("read_capture failed: %r" % (exc,), flush=True)
        print("=== server log: capture lines ===", flush=True)
        print(srv.log_tail(4000), flush=True)
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
