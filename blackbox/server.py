"""Minimal manager/client for the capture_inline llama-server (mode A+).

Launches llama-server with DETSON_OFF=1 and CAPTURE_ACTIVS=<run>/activs.bin in
a dedicated empty working directory (empty layers2save), waits on /health,
exposes greedy /completion + /tokenize + /detokenize helpers, and kills the
process group cleanly.  The backend LLM is never modified by the ladder.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import requests

from . import capture_log

DEFAULT_MODEL = os.environ.get(
    "B0_MODEL", "/home/xtof/ggufs/Luciole-8B-Instruct-1.1-Q4_K_M.gguf")


def _candidate_server_bins():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    cands = [
        os.environ.get("B0_INLINE_SERVER"),
        os.environ.get("INLINE_SERVER"),
        os.environ.get("CAPTURE_SERVER_BIN"),
        os.environ.get("LLAMA_SERVER_BIN"),
        "/home/xtof/git/llama.cpp_inline/build_inline/bin/llama-server",
        os.path.join(repo, "build_inline", "bin", "llama-server"),
        os.path.join(repo, "build_g", "bin", "llama-server"),
        os.path.join(repo, "build", "bin", "llama-server"),
        "/home/xtof/git/github/llama.cpp/build_inline/bin/llama-server",
    ]
    return [c for c in cands if c]


def resolve_server_bin(server_bin: Optional[str] = None) -> str:
    if server_bin:
        return server_bin
    for c in _candidate_server_bins():
        if os.path.exists(c):
            return c
    cands = _candidate_server_bins()
    return cands[0] if cands else "llama-server"


def find_free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ServerError(RuntimeError):
    pass


class InlineServer:
    """Capture-inline llama-server process + HTTP/capture client."""

    def __init__(self, model: Optional[str] = None,
                 server_bin: Optional[str] = None,
                 port: Optional[int] = None,
                 ctx: int = 8192,
                 ngl: int = 99,
                 run_dir: Optional[str] = None,
                 activs_path: Optional[str] = None,
                 layers2save_content: str = "",
                 extra_args: Optional[Sequence[str]] = None,
                 env: Optional[Dict[str, str]] = None,
                 log_path: Optional[str] = None,
                 health_timeout: float = 600.0,
                 request_timeout: float = 600.0,
                 n_threads: Optional[int] = None,
                 cleanup: bool = False):
        self.model = model or os.environ.get("B0_MODEL") or DEFAULT_MODEL
        self.server_bin = resolve_server_bin(server_bin)
        self.host = "127.0.0.1"
        self.port = int(port) if port is not None else find_free_port(self.host)
        self.ctx = int(ctx)
        self.ngl = int(ngl)
        self._own_run_dir = run_dir is None
        self.run_dir = os.path.abspath(run_dir or tempfile.mkdtemp(
            prefix="blackbox_ladder_"))
        os.makedirs(self.run_dir, exist_ok=True)
        self.activs_path = os.path.abspath(
            activs_path or os.path.join(self.run_dir, "activs.bin"))
        os.makedirs(os.path.dirname(self.activs_path), exist_ok=True)
        self.layers2save_path = os.path.join(self.run_dir, "layers2save")
        self.layers2save_content = layers2save_content
        self.log_path = os.path.abspath(
            log_path or os.path.join(self.run_dir, "server.log"))
        self.extra_args = list(extra_args or [])
        self.extra_env = dict(env or {})
        self.health_timeout = float(health_timeout)
        self.request_timeout = float(request_timeout)
        self.n_threads = n_threads
        self.cleanup = cleanup
        self.proc: Optional[subprocess.Popen] = None
        self._log_fp = None
        self.url = "http://%s:%d" % (self.host, self.port)
        self.capture = capture_log.CaptureLog(self.activs_path)
        self.start_elapsed: Optional[float] = None

    def _build_cmd(self) -> List[str]:
        cmd = [self.server_bin, "-m", self.model,
               "-ngl", str(self.ngl), "-c", str(self.ctx),
               "--port", str(self.port), "--no-webui", "--no-warmup",
               "--parallel", "1"]
        if self.n_threads:
            cmd += ["--threads", str(int(self.n_threads)),
                    "--threads-batch", str(int(self.n_threads))]
        cmd += self.extra_args
        return cmd

    def _build_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env.pop("LADDER_BIN", None)
        env.pop("LADDER_CPP", None)
        env.pop("LADDER_GRAPH", None)
        env["DETSON_OFF"] = "1"
        env["CAPTURE_ACTIVS"] = self.activs_path
        env.update(self.extra_env)
        return env

    def _prepare_run_dir(self):
        os.makedirs(self.run_dir, exist_ok=True)
        # never leave a stale non-empty layers2save in the server cwd
        with open(self.layers2save_path, "w") as f:
            f.write(self.layers2save_content or "")
        with open(self.activs_path, "wb"):
            pass
        self.capture = capture_log.CaptureLog(self.activs_path)

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return self
        self._prepare_run_dir()
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        self._log_fp = open(self.log_path, "w", errors="replace")
        cmd = self._build_cmd()
        env = self._build_env()
        kwargs = dict(cwd=self.run_dir, env=env,
                      stdout=self._log_fp, stderr=subprocess.STDOUT)
        if os.name != "nt":
            kwargs["preexec_fn"] = os.setsid
        try:
            self.proc = subprocess.Popen(cmd, **kwargs)
        except Exception:
            self._log_fp.close()
            self._log_fp = None
            raise
        t0 = time.time()
        self.wait_health(timeout=self.health_timeout)
        self.start_elapsed = time.time() - t0
        return self

    def log_tail(self, max_chars: int = 4000) -> str:
        try:
            with open(self.log_path, "r", errors="replace") as f:
                data = f.read()
            return data[-max_chars:]
        except Exception:
            return ""

    def wait_health(self, timeout: Optional[float] = None,
                    poll: float = 0.5) -> float:
        timeout = self.health_timeout if timeout is None else float(timeout)
        t0 = time.time()
        deadline = t0 + timeout
        while True:
            if self.proc is not None and self.proc.poll() is not None:
                raise ServerError(
                    "llama-server exited rc=%s; log tail:\n%s" %
                    (self.proc.returncode, self.log_tail()))
            try:
                r = requests.get(self.url + "/health", timeout=2.0)
                if r.status_code == 200:
                    return time.time() - t0
            except requests.RequestException:
                pass
            if time.time() >= deadline:
                raise ServerError(
                    "llama-server health timeout after %.1fs; log tail:\n%s" %
                    (timeout, self.log_tail()))
            time.sleep(poll)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, timeout: float = 30.0):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    if os.name != "nt":
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            except ProcessLookupError:
                pass
        self.proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None
        if self.cleanup and self._own_run_dir:
            shutil.rmtree(self.run_dir, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False

    # ------------------------------------------------------------- capture
    def mark(self) -> int:
        return capture_log.mark(self.activs_path)

    def reset_capture(self) -> int:
        with open(self.activs_path, "wb"):
            pass
        self.capture = capture_log.CaptureLog(self.activs_path)
        return 0

    def read_capture(self, offset: Optional[int] = None,
                     min_rows: int = 0,
                     timeout: float = 5.0,
                     poll: float = 0.05,
                     raise_on_timeout: bool = False):
        off = self.capture.off if offset is None else int(offset)
        return capture_log.read_since(
            self.activs_path, off, timeout=timeout, poll=poll,
            min_rows=min_rows, raise_on_timeout=raise_on_timeout)

    # ------------------------------------------------------------- HTTP API
    def tokenize(self, content: str, parse_special: bool = True,
                 add_special_tokens: Optional[bool] = None) -> List[int]:
        body: Dict[str, Any] = {"content": content,
                                "parse_special": bool(parse_special)}
        if add_special_tokens is not None:
            body["add_special"] = bool(add_special_tokens)
        r = requests.post(self.url + "/tokenize", json=body,
                          timeout=self.request_timeout)
        if r.status_code // 100 != 2:
            raise ServerError("tokenize failed %d: %s" %
                              (r.status_code, r.text[:1000]))
        j = r.json()
        return [int(t) for t in j.get("tokens", [])]

    def detokenize(self, tokens: Sequence[int]) -> str:
        body = {"tokens": [int(t) for t in tokens]}
        r = requests.post(self.url + "/detokenize", json=body,
                          timeout=self.request_timeout)
        if r.status_code // 100 != 2:
            raise ServerError("detokenize failed %d: %s" %
                              (r.status_code, r.text[:1000]))
        j = r.json()
        return j.get("content", j.get("prompt", ""))

    def completion(self, prompt: Union[str, Sequence[int]],
                   n_predict: int = 1,
                   cache_prompt: bool = True,
                   temperature: float = 0.0,
                   stop: Optional[Sequence[str]] = None,
                   return_tokens: bool = True,
                   timeout: Optional[float] = None,
                   **extra) -> Dict[str, Any]:
        if isinstance(prompt, str):
            p = prompt
        else:
            p = [int(t) for t in prompt]
        if stop is None:
            stop = ["<|im_start|>"]
        body: Dict[str, Any] = {
            "prompt": p,
            "n_predict": int(n_predict),
            "cache_prompt": bool(cache_prompt),
            "temperature": float(temperature),
            "top_k": 1,
            "top_p": 1.0 if temperature <= 0 else 0.95,
            "return_tokens": bool(return_tokens),
            "stream": False,
            "stop": list(stop),
        }
        body.update(extra)
        r = requests.post(self.url + "/completion", json=body,
                          timeout=timeout or self.request_timeout)
        if r.status_code // 100 != 2:
            raise ServerError("completion failed %d: %s" %
                              (r.status_code, r.text[:2000]))
        return r.json()

    def complete_and_capture(self, prompt_ids: Sequence[int],
                             n_predict: int = 1,
                             min_rows: int = 0,
                             capture_timeout: float = 5.0,
                             capture_poll: float = 0.05,
                             **kwargs) -> Dict[str, Any]:
        off = self.mark()
        t0 = time.perf_counter()
        resp = self.completion(prompt_ids, n_predict=n_predict, **kwargs)
        t_req = time.perf_counter() - t0
        t1 = time.perf_counter()
        batch = self.read_capture(off, min_rows=min_rows,
                                  timeout=capture_timeout,
                                  poll=capture_poll)
        t_cap = time.perf_counter() - t1
        toks = resp.get("tokens")
        if toks is None:
            toks = []
        return {
            "response": resp,
            "tokens": [int(t) for t in toks],
            "content": resp.get("content", ""),
            "timings": resp.get("timings", {}),
            "capture": batch,
            "offset": int(off),
            "new_off": int(batch.new_off),
            "http_ms": t_req * 1000.0,
            "capture_ms": t_cap * 1000.0,
            "capture_bytes": int(batch.new_off - off),
        }


# compatibility aliases
CaptureServer = InlineServer
ServerManager = InlineServer


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Smoke-test the inline capture server")
    ap.add_argument("--model", default=os.environ.get("B0_MODEL", DEFAULT_MODEL))
    ap.add_argument("--server-bin", default=None)
    ap.add_argument("--ngl", type=int, default=int(os.environ.get("NGL", "0")))
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("--max-new", type=int, default=8)
    args = ap.parse_args(argv)
    srv = InlineServer(model=args.model, server_bin=args.server_bin,
                       ngl=args.ngl)
    try:
        srv.start()
        ids = srv.tokenize(args.prompt, parse_special=True)
        print("prompt ids:", ids)
        out = []
        ctx = list(ids)
        for _ in range(args.max_new):
            r = srv.complete_and_capture(ctx, n_predict=1,
                                         min_rows=1 if out else len(ctx))
            if not r["tokens"]:
                break
            t = r["tokens"][0]
            out.append(t)
            ctx.append(t)
        print("out ids:", out)
        print("text:", srv.detokenize(out))
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
