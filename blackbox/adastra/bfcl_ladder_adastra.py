#!/usr/bin/env python3
"""Run BFCL through an OpenAI-compatible proxy using the Option-2 ladder.

The proxy accepts /v1/chat/completions from the official BFCL CLI, renders the
conversation with llama-server /apply-template + /tokenize, runs the
capture_inline Option-2 prompt-rewrite decode loop (ladder + static head), and
parses the generated [THINK]/[TOOL_CALLS] output back into an OpenAI message.
Only one request is in flight (BFCL --num-threads 1); one capture server/slot.
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import requests

BASE = os.environ.get("BB_BASE", "/lus/home/PERSO/grp_ccerisara/ccerisara")
XP = os.environ.get("BB_XP", "/lus/home/CT10/cad18201/ccerisara/xp")
BB_ROOT = os.environ.get("BB_ROOT", os.path.join(BASE, "bb_xp"))
BFCL_REPO = os.environ.get(
    "BB_BFCL_REPO",
    "/lus/home/CT10/cad18201/ccerisara/bfcl/gorilla/berkeley-function-call-leaderboard")
BFCL_VENV = os.environ.get("BB_BFCL_VENV",
                           "/lus/home/CT10/cad18201/ccerisara/bfcl/venv")
DEFAULT_MODEL = os.environ.get(
    "BB_MODEL",
    "/lus/home/CT10/cad18201/ccerisara/ggufs/"
    "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_STATIC = os.environ.get(
    "BB_STATIC", os.path.join(XP, "data", "nemo95b.static.npz"))
DEFAULT_LADDER = os.environ.get(
    "BB_LADDER", os.path.join(XP, "data", "rl_envs", "ladder_rl_envs_lr1em05.pt"))
DEFAULT_BIN = os.environ.get("BB_BIN",
                             os.path.join(BASE, "llama_new", "build", "bin", "llama-server"))

if BB_ROOT not in sys.path:
    sys.path.insert(0, BB_ROOT)


def find_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def parse_tool_calls(text, prefix="call"):
    """Parse Mistral/Nemo [TOOL_CALLS]name[ARGS]{...} blocks from text."""
    calls = []
    spans = []
    pos = 0
    marker = "[TOOL_CALLS]"
    args_marker = "[ARGS]"
    dec = json.JSONDecoder()
    while True:
        i = text.find(marker, pos)
        if i < 0:
            break
        j = text.find(args_marker, i + len(marker))
        if j < 0:
            break
        name = text[i + len(marker):j].strip()
        k = text.find(marker, j + len(args_marker))
        end = k if k >= 0 else len(text)
        arg_start = j + len(args_marker)
        arg_raw = text[arg_start:end].strip()
        # Full JSON object if possible; otherwise decode the first JSON value.
        args_str = arg_raw
        try:
            obj = json.loads(arg_raw)
            args_str = json.dumps(obj, ensure_ascii=False,
                                  separators=(",", ":"))
            used = len(arg_raw)
        except Exception:
            obj = None
            used = 0
            brace = min([p for p in (arg_raw.find("{"), arg_raw.find("["))
                         if p >= 0] or [-1])
            if brace >= 0:
                try:
                    obj, rel_end = dec.raw_decode(arg_raw[brace:])
                    args_str = json.dumps(obj, ensure_ascii=False,
                                          separators=(",", ":"))
                    used = brace + rel_end
                except Exception:
                    pass
        if name:
            calls.append({"name": name, "arguments": args_str})
        # Skip this call span; if raw text follows args before next call leave
        # it as content (usually empty for tool-call turns).
        spans.append((i, arg_start + max(0, used or len(arg_raw))))
        pos = arg_start + max(1, len(arg_raw))
        if k < 0:
            break
    # Content = text with tool-call blocks removed, thinking stripped earlier.
    pieces = []
    last = 0
    for s, e in spans:
        pieces.append(text[last:s])
        last = e
    pieces.append(text[last:])
    content = "".join(pieces).strip()
    return (content or None), calls


def parse_assistant_text(text):
    reasoning = None
    rest = text
    # Extract reasoning from [THINK]...[/THINK]; tolerate unclosed [THINK].
    m = re.search(r"\[THINK\](.*?)\[/THINK\]", text, re.S)
    if m:
        reasoning = m.group(1).strip() or None
        rest = text[:m.start()] + text[m.end():]
    elif "[THINK]" in text:
        i = text.find("[THINK]")
        reasoning = text[i + len("[THINK]"):].strip() or None
        rest = text[:i]
    rest = rest.replace("</THINK>", "")
    content, calls = parse_tool_calls(rest)
    if content is not None:
        content = content.strip()
        if not content:
            content = None
    return content, calls, reasoning


def erase_slot(url, slot=0):
    try:
        r = requests.post("%s/slots/%d?action=erase" % (url, slot),
                          timeout=30.0)
        if r.status_code // 100 != 2:
            print("[ladder-proxy] erase_slot HTTP %s: %s" %
                  (r.status_code, r.text[:300]), flush=True)
            return False
        return True
    except Exception as e:
        print("[ladder-proxy] erase_slot exception: %r" % (e,), flush=True)
        return False


class ProxyContext:
    def __init__(self, args, srv, static, ladder, eos_ids):
        self.args = args
        self.srv = srv
        self.static = static
        self.ladder = ladder
        self.eos_ids = eos_ids
        self.bos_id = args.bos_id
        self.lock = threading.Lock()
        self.req_idx = 0
        self.trace_path = os.path.join(args.project_root, "ladder_requests.jsonl")
        os.makedirs(args.project_root, exist_ok=True)
        self.trace_fp = open(self.trace_path, "a", buffering=1)
        self.total_prompt_tokens = 0
        self.total_gen_tokens = 0

    def log(self, rec):
        self.trace_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.trace_fp.flush()
        print("[ladder-proxy] " + json.dumps(rec, ensure_ascii=False),
              flush=True)

    def handle_chat(self, body):
        from blackbox.generate import decode_prompt_rewrite
        t0 = time.time()
        with self.lock:
            self.req_idx += 1
            rid = self.req_idx
            messages = body.get("messages", [])
            template_body = {"messages": messages}
            if body.get("tools"):
                template_body["tools"] = body["tools"]
            if body.get("tool_choice") is not None:
                template_body["tool_choice"] = body["tool_choice"]
            if body.get("parallel_tool_calls") is not None:
                template_body["parallel_tool_calls"] = body["parallel_tool_calls"]
            if body.get("chat_template_kwargs"):
                template_body["chat_template_kwargs"] = body["chat_template_kwargs"]
            if body.get("reasoning_effort") is not None:
                template_body["reasoning_effort"] = body["reasoning_effort"]
            r = requests.post(self.srv.url + "/apply-template",
                              json=template_body, timeout=120.0)
            if r.status_code // 100 != 2:
                raise RuntimeError("apply-template failed %d: %s" %
                                   (r.status_code, r.text[:1000]))
            prompt = r.json()["prompt"]
            ids = self.srv.tokenize(prompt, parse_special=True,
                                    add_special_tokens=False)
            bos_added = False
            if self.bos_id is not None and (not ids or int(ids[0]) != int(self.bos_id)):
                ids = [int(self.bos_id)] + list(ids)
                bos_added = True
            erased = erase_slot(self.srv.url, 0)
            if not erased:
                # fallback: if erase endpoint is unavailable, keep going; the
                # first prefill will either match or raise alignment error.
                print("[ladder-proxy] WARNING: slot erase failed", flush=True)
            res = decode_prompt_rewrite(
                self.srv, self.static, self.ladder, ids,
                max_new_tokens=int(self.args.predict),
                eos_ids=self.eos_ids,
                max_ctx=int(self.args.ctx),
                check_cache=True,
                device=self.args.device,
                reset_capture=True,
                capture_timeout=float(self.args.capture_timeout),
                capture_poll=0.05,
                completion_kwargs={"stop": []})
            gen_tokens = list(res.get("gen_tokens") or [])
            if gen_tokens and int(gen_tokens[-1]) in self.eos_ids:
                gen_tokens = gen_tokens[:-1]
            text = self.srv.detokenize(gen_tokens) if gen_tokens else ""
            content, calls, reasoning = parse_assistant_text(text)
            tool_calls = []
            for i, c in enumerate(calls):
                args = c["arguments"]
                try:
                    json.loads(args)
                except Exception:
                    # Malformed/truncated JSON arguments from the model:
                    # keep the call but make arguments valid JSON so later
                    # /apply-template calls on this conversation do not fail.
                    args = json.dumps({"_raw_truncated": args},
                                      ensure_ascii=False)
                tool_calls.append({
                    "id": "call_%s_%d_%d" % (uuid.uuid4().hex[:12], rid, i),
                    "type": "function",
                    "function": {"name": c["name"],
                                 "arguments": args},
                })
            message = {"role": "assistant", "content": content}
            if reasoning is not None:
                message["reasoning_content"] = reasoning
            if tool_calls:
                message["tool_calls"] = tool_calls
            prompt_tok = len(ids)
            gen_tok = len(gen_tokens)
            self.total_prompt_tokens += prompt_tok
            self.total_gen_tokens += gen_tok
            tele = res.get("telemetry") or []
            def _mean(k):
                vals = [float(x[k]) for x in tele if x.get(k) is not None]
                return float(np.mean(vals)) if vals else None
            rec = {
                "req": rid, "prompt_tokens": prompt_tok,
                "gen_tokens": gen_tok, "steps": len(tele),
                "stop_reason": res.get("stop_reason"),
                "mismatch_count": res.get("mismatch_count"),
                "mismatch_rate": res.get("mismatch_rate"),
                "tool_calls": len(tool_calls),
                "wall_ms": float(res.get("wall_ms", 0.0)),
                "total_ms": (time.time() - t0) * 1000.0,
                "http_ms": _mean("http_ms"),
                "capture_ms": _mean("capture_ms"),
                "ladder_ms": _mean("ladder_ms"),
                "head_ms": _mean("head_ms"),
                "erased": bool(erased),
                "bos_added": bool(bos_added),
            }
            self.log(rec)
            finish = "tool_calls" if tool_calls else "stop"
            resp = {
                "id": "chatcmpl-%s" % uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "mistral5-nano"),
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish,
                }],
                "usage": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": gen_tok,
                    "total_tokens": prompt_tok + gen_tok,
                },
            }
            return resp


def make_handler(ctx):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def _send(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send(200, {"status": "ok"})
            elif self.path.startswith("/v1/models"):
                self._send(200, {"object": "list", "data": [
                    {"id": "mistral5-nano", "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            try:
                ln = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(ln)
                body = json.loads(raw.decode("utf-8"))
                resp = ctx.handle_chat(body)
                self._send(200, resp)
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print("[ladder-proxy] ERROR: %s\n%s" % (e, tb), flush=True)
                self._send(500, {"error": {"message": str(e), "type": "server_error"}})

    return Handler


def run_bfcl(cmd, env, log_path):
    print("[bfcl] $ " + " ".join(cmd), flush=True)
    t0 = time.time()
    with open(log_path, "a") as lf:
        lf.write("\n===== %s =====\n" % " ".join(cmd))
        proc = subprocess.Popen(cmd, cwd=BFCL_REPO, env=env,
                                stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.wait()
    dt = time.time() - t0
    try:
        txt = open(log_path, errors="replace").read()
        tail = "\n".join(txt.splitlines()[-30:])
        print(tail, flush=True)
    except Exception:
        pass
    print("[bfcl] rc=%s elapsed=%.1fs" % (rc, dt), flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--static", default=DEFAULT_STATIC)
    ap.add_argument("--ladder", default=DEFAULT_LADDER)
    ap.add_argument("--server-bin", default=DEFAULT_BIN)
    ap.add_argument("--alias", default="mistral5-nano")
    ap.add_argument("--model-id", default="mistral5-nano-FC")
    ap.add_argument("--categories", default="irrelevance,multi_turn")
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=1,
                    help="must be 1: Option 2 capture uses one slot")
    ap.add_argument("--predict", type=int, default=2048)
    ap.add_argument("--eos-ids", default="2")
    ap.add_argument("--bos-id", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--health-timeout", type=float, default=2400.0)
    ap.add_argument("--capture-timeout", type=float, default=120.0)
    ap.add_argument("--partial-eval", action="store_true")
    ap.add_argument("--allow-overwrite", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    import torch
    from blackbox.server import InlineServer
    from blackbox.static_weights import load_static_weights
    from blackbox.ladder_model import load_ladder

    torch.set_num_threads(int(args.threads))
    project = os.path.abspath(args.project_root)
    os.makedirs(project, exist_ok=True)
    run_dir = os.path.join(project, "server_run")
    os.makedirs(run_dir, exist_ok=True)
    shm_dir = os.environ.get("BB_SHM_DIR")
    if shm_dir:
        os.makedirs(shm_dir, exist_ok=True)
        activs_path = os.path.join(shm_dir, "activs.bin")
        server_log = os.path.join(shm_dir, "server.log")
    else:
        activs_path = None
        server_log = os.path.join(project, "server.log")
    slot_dir = os.path.abspath(os.path.join(project, "slots"))
    os.makedirs(slot_dir, exist_ok=True)
    with open(os.path.join(run_dir, "layers2save"), "w") as f:
        f.write("")
    if args.ids_file:
        shutil.copyfile(args.ids_file,
                        os.path.join(project, "test_case_ids_to_generate.json"))
    print("[ladder-bfcl] loading static %s and ladder %s" %
          (args.static, args.ladder), flush=True)
    t0 = time.time()
    static = load_static_weights(args.static, args.model)
    ladder = load_ladder(args.ladder, device=args.device)
    print("[ladder-bfcl] static+ladder loaded in %.1fs" % (time.time() - t0),
          flush=True)
    eos_ids = [int(x) for x in args.eos_ids.replace(",", " ").split()]
    srv = InlineServer(
        model=args.model, server_bin=args.server_bin,
        ctx=args.ctx, ngl=args.ngl, n_threads=args.threads,
        run_dir=run_dir,
        activs_path=activs_path,
        log_path=server_log,
        env={"LOGITS_ALL": "1"},
        extra_args=["--jinja", "--alias", args.alias,
                    "--slot-save-path", slot_dir],
        health_timeout=args.health_timeout,
        request_timeout=1800.0, cleanup=False)
    t0 = time.time()
    print("[ladder-bfcl] starting llama-server (%s)..." % srv.url, flush=True)
    srv.start()
    print("[ladder-bfcl] server up in %.1fs (%.1fs total)" %
          (srv.start_elapsed or 0.0, time.time() - t0), flush=True)
    ctx = ProxyContext(args, srv, static, ladder, set(eos_ids))
    httpd = ThreadingHTTPServer(("127.0.0.1", find_free_port()),
                                make_handler(ctx))
    proxy_port = httpd.server_address[1]
    proxy_url = "http://127.0.0.1:%d" % proxy_port
    print("[ladder-bfcl] proxy at %s; server at %s" %
          (proxy_url, srv.url), flush=True)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    with open(os.path.join(project, ".env"), "w") as f:
        f.write("OPENAI_API_KEY=EMPTY\n")
        f.write("OPENAI_BASE_URL=%s/v1\n" % proxy_url)

    benv = dict(os.environ)
    benv["BFCL_PROJECT_ROOT"] = project
    benv["OPENAI_API_KEY"] = "EMPTY"
    benv["OPENAI_BASE_URL"] = proxy_url + "/v1"
    benv["REMOTE_OPENAI_BASE_URL"] = proxy_url + "/v1"
    benv["PYTHONUNBUFFERED"] = "1"
    benv["TOKENIZERS_PARALLELISM"] = "false"
    benv.pop("CUDA_VISIBLE_DEVICES", None)
    bfcl_bin = os.path.join(BFCL_VENV, "bin", "bfcl")
    log_path = os.path.join(project, "bfcl_commands.log")
    rc = 0
    try:
        if not args.skip_generate:
            gcmd = [bfcl_bin, "generate", "--model", args.model_id,
                    "--test-category", args.categories,
                    "--skip-server-setup", "--num-threads", "1",
                    "--result-dir", "result"]
            if args.ids_file:
                gcmd.append("--run-ids")
            if args.allow_overwrite:
                gcmd.append("--allow-overwrite")
            rc |= run_bfcl(gcmd, benv, log_path)
        if not args.skip_eval:
            ecmd = [bfcl_bin, "evaluate", "--model", args.model_id,
                    "--test-category", args.categories,
                    "--result-dir", "result"]
            if args.ids_file or args.partial_eval:
                ecmd.append("--partial-eval")
            rc |= run_bfcl(ecmd, benv, log_path)
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except Exception:
            pass
        try:
            ctx.trace_fp.close()
        except Exception:
            pass
        srv.stop()
        print("[ladder-bfcl] done rc=%s total_prompt=%d total_gen=%d" %
              (rc, ctx.total_prompt_tokens, ctx.total_gen_tokens), flush=True)
        for sub in ("result", "score"):
            d = os.path.join(project, sub)
            if os.path.isdir(d):
                for root, dirs, files in os.walk(d):
                    for fn in sorted(files):
                        print("[artifact] " + os.path.join(root, fn), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
