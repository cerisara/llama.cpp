# This program launches llama.cpp and connects to it through a shared RAM memory zone and 2 semaphores
# It exposes a method to run a rollout on a sentence and get the latent activations from llama.cpp
# An example method saveActivations() shows at the end how to use this code

# WARNING: with MoE, the prefill may be splitted into several chunks!

# Environment variables to control the program:
# SAVE_EMB=result_output to save the embeddings

# (txt)  --> xllamacpp --> llama-server API --> (chatML) --> LLM --> (activations) --> xllamacpp --> python_handler
# pi --> (json) --> xllamacpp --> llama-server API --> (chatML) --> LLM --> (activations) --> xllamacpp --> python_handler
# llama-server /v1/completions: does not apply chat-template! but still adds bos/eos?
# llama-server /v1/chat/completions: expects JSON, then apply chat-template and generates
# llama-server /apply-template: expects JSON, then apply chat-template and output

import os
import sys
import mmap
import gzip
import subprocess
import numpy as np
from posix_ipc import Semaphore, SharedMemory, BusyError
import time
import threading
import signal
import requests
import json

NTOKS2GEN = int(os.environ.get("NTOKS", 5))
# when NTOKS is not set, serve mode generates until end-of-sentence instead
# of a fixed number of tokens (n_predict = -1 in llama.cpp means "infinite")
NTOKS_IS_SET = "NTOKS" in os.environ
PORT = "8257"
SHM_NAME = "/ring_buffer_demo"
SEM_C2P = "/c2py_sem"
SEM_P2C = "/py2c_sem"

try:
    with open("layers2save") as f:
        layers = []
        for line in f: layers.append(line.strip())
    nlayers = len(layers)
except: nlayers,layers=0,[]
print("detlayers",layers,nlayers)

# SAVE_EMB dumps the unembedding matrix (detembeds.bin). The dump hook only
# works when that tensor is whole and in host memory: run all layers on CPU
# (ngl 0) and avoid GPU/CPU splits. Otherwise offload greedily.
save_emb = bool(os.environ.get("SAVE_EMB"))

def build_opts(modnom):
    # the model filename usually embeds whether it is a MoE (e.g. "A3B");
    # the check is only used to pick sensible GPU/CPU offload defaults
    if "b-a" in modnom.lower():
        # MoE
        OPTS = ["--no-mmap", "--temp", "0"]
        if not save_emb:
            # push the experts of the first 30 layers to RAM to fit e.g. 35B on GPU
            OPTS += ["--n-gpu-layers", "999", "--n-cpu-moe", "30"]
        else:
            OPTS += ["--n-gpu-layers", "0"]
    else:
        # dense (NGL env override forces CPU-only inference on machines with a GPU)
        OPTS = ["-ngl", os.environ.get("NGL", "0" if save_emb else "99"), "--temp", "0"]
    return OPTS

class DummyHandler:
    # consumes and prints every activation sent by llama.cpp while it is
    # initializing (warmup or leftovers from a previous run).
    def processActivations(self, actbig, i, node_name=""):
        print("DUMMY consuming activation "+str(i)+" shape="+str(actbig.shape)+" first="+str(actbig.flatten()[:5]))
        return None # do not modify activations

class SharedMem(threading.Thread):
    def __init__(self, activsHandler, listening_event):
        self.activsHandler = activsHandler
        self.listening_event = listening_event
        self.stopped = threading.Event()
        threading.Thread.__init__(self)
        self.daemon = True

    def get_handler(self):
        # use the dummy handler until llama.cpp is really ready (listening text
        # seen), then switch to the real handler from main and drop the dummy
        if self.listening_event.is_set():
            return self.activsHandler
        return DummyHandler()

    def run(self):
        # this function is executed in a separate thread:
        # it listens to llamacpp and calls a ladder method when the forward pass has reached the last LLM layer
        print("sharedmem thread started")
        while True:
            # wait for llama-server to create the shared memory file
            try:
                self.fd = os.open("/dev/shm" + SHM_NAME, os.O_RDWR)
                break
            except FileNotFoundError:
                pass
            if self.stopped.is_set():
                return
            time.sleep(1)
        # ensure the shared file is at least as big as the C++ buffer, even if a
        # stale /dev/shm/ring_buffer_demo from a previous run still exists
        os.ftruncate(self.fd, 4*70000000)
        self.mm = mmap.mmap(self.fd, 4*70000000) # 4 because in C++ the size is given in float32!
                                           # must match SharedMemory.buffers in tools/server/server.cpp
        self.buf = memoryview(self.mm)
        while True:
            # wait for C++ to create the semaphores
            try:
                self.sem_c2p = Semaphore(SEM_C2P)
                self.sem_py2c = Semaphore(SEM_P2C)
                break
            except: pass
            if self.stopped.is_set():
                return
            time.sleep(1)
        print("sharedmem thread detected semaphores; now listen to llamacpp activations")

        fincpp = False
        layer = 0        # index of the current layer within a forward pass
        prev_name = None # name of the previous layer
        while not fincpp:
            # Wait for C++ to fill buffer
            print('python wait layer',layer)
            # acquire with a timeout so a SIGTERM-killed llama-server (which
            # never posts the sentinel/semaphore) cannot wedge us here forever
            while True:
                try:
                    self.sem_c2p.acquire(timeout=0.5)
                    break
                except (TimeoutError, BusyError):
                    if self.stopped.is_set():
                        break
            if self.stopped.is_set():
                fincpp = True
                print("stop requested; ending the listener loop")
                break
            print("now reading layer from shared buffer",layer)
            vec, name_str = self.get_buffer_view()
            if vec is None:
                # llamacpp is quitting: it warns this listener by writing the
                # sentinel magic value 424242
                fincpp = True
                print("llamacpp stopped; ending the listener loop")
                break

            if len(vec)==0:
                print("python got empty c++ vector")
            else:
                actbig = np.array(vec, copy=True)
                ne1, ne0 = actbig.shape
                # each forward pass is a full layer progression (per ubatch), so
                # a name change means we moved to the next layer
                if name_str != prev_name:
                    if prev_name is not None: layer += 1
                    prev_name = name_str
                print("detdebug",name_str, prev_name, layer, nlayers)
                is_last = name_str == layers[-1] # last layer before the unembedding
                handler = self.get_handler()
                y = handler.processActivations(actbig, 0, name_str)
                if y is None:
                    pass
                elif not is_last:
                    # llamacpp only reads the last layer back, ignore the rest
                    print("WARNING: handler modified non-last layer "+str(layer % nlayers)+" node="+name_str +" changes ignored")
                else:
                    # last layer: write the modified last token back before
                    # llamacpp uses it for the unembedding. llama-server only
                    # samples the last token of each forward pass, so modifying
                    # every ubatch's last layer last row is harmless except on
                    # the final one, which is the one that matters.
                    self.write_last_token(np.asarray(y, dtype=np.float32), ne1)
            print("gonna tell llamacpp to continue")
            self.sem_py2c.release()
        print("xllamacpp stopping; removing semaphores1")
        os.system('rm -f /dev/shm/sem.py2c_sem')
        os.system('rm -f /dev/shm/sem.c2py_sem')
 
    def write_last_token(self, y, ne1):
        # write the modified last token of the last layer back into shared RAM,
        # at the position llamacpp reads it from for the unembedding
        ne0 = y.shape[-1]
        off = 4 * (102 + (ne1 - 1) * ne0) # skip node name (100) + ne1 + ne0
        self.buf[off : off + 4*ne0] = y[-1].astype(np.float32, copy=False).tobytes()

    def get_buffer_view(self):
        # Check C++ sentinel at position 0 (written during cleanup)
        if np.frombuffer(bytes(self.buf[0:4]), dtype=np.float32).item() == 424242:
            return None, None
        start = 0
        # C++ stores: name (100 floats) -> ne1 -> ne0 -> tensor data
        # read the 100-char node name (stored as 100 float32 values in C++)
        name_floats = np.frombuffer(bytes(self.buf[start : start + 100*4]), dtype=np.float32)
        name_bytes = name_floats.astype(np.uint8)
        name_str = name_bytes.tobytes().split(b'\x00')[0].decode('ascii', errors='replace')
        start += 100*4
        mv = self.buf[start : start + 4]
        start += 4
        ne1 = int(np.frombuffer(mv, dtype=np.float32).item())
        mv = self.buf[start : start + 4]
        start += 4
        ne0 = int(np.frombuffer(mv, dtype=np.float32).item())
        mv = self.buf[start : start + 4*ne0*ne1]
        vec = np.frombuffer(mv, dtype=np.float32)
        vec = vec.reshape((ne1, ne0))
        # for i in range(ne1): print(vec[i][0])
        return vec, name_str

    def detokenize(self, toks):
        url = "http://localhost:"+PORT+"/detokenize"
        data = { "tokens": [int(x) for x in toks] }
        headers = { "Content-Type": "application/json" }
        response = requests.post(url, json=data, headers=headers)
        print("Status code:", response.status_code)
        sout = response.json()
        print("detoken", sout.keys())
        u = sout['content'] 
        return u
 
    def tokenize(self, prompt):
        url = "http://localhost:"+PORT+"/tokenize"
        data = { "content": prompt }
        headers = { "Content-Type": "application/json" }
        response = requests.post(url, json=data, headers=headers)
        sout = response.json()
        protoks = sout['tokens'] 
        return protoks
 
    def rollout_gen(self, prompt, n_predict=NTOKS2GEN, stop=None, temperature=None):
        # this method is used when running inference on a file
        url = "http://localhost:"+PORT+"/completions"
        data = {"prompt" : prompt, "return_tokens": True, "cache_prompt": False,
                "n_predict": n_predict}
        if stop is not None:
            data["stop"] = stop
        if temperature is not None:
            data["temperature"] = temperature
        headers = { "Content-Type": "application/json" }
        print("sending prompt to llama.cpp completions")
        # print the token ids of the prompt, as the completions response only
        # returns the generated tokens
        # don't need to do that anymore as the tokens are saved from the first node?
        # ptoks = self.tokenize(prompt)
        # print("PROMPT_TOKENS", ptoks)
        response = requests.post(url, json=data, headers=headers)
        sout = response.json()
        print("Status code:", response.status_code)
        print("Response body:", len(sout))
        for k in sout.keys():
            print("RESP",k,sout[k])
        if str(response.status_code)[0]=="2" and sout!=None: return sout['content'], sout['tokens']
        return None

    def raw_rollout(self, req, endpoint):
        # this method is used when running inference as a server
        # post a client payload unchanged to one of llama-server's OpenAI endpoints
        # and return the raw (already OpenAI-formatted) response
        url = "http://localhost:"+PORT+endpoint
        headers = { "Content-Type": "application/json" }
        print("sending raw payload to llama-server", endpoint, flush=True)
        response = requests.post(url, json=req, headers=headers)
        print("Status code:", response.status_code, flush=True)
        if str(response.status_code)[0] != "2":
            # capture llama-server's actual error so it's not swallowed by the
            # generic "llama.cpp rollout failed" 500 we relay to the client
            print("UPSTREAM ERROR BODY:", response.text[:2000], flush=True)
            return None
        # return the OpenAI-formatted response so the handler can relay it as 200
        return response.json()

    def raw_rollout_stream(self, req, endpoint):
        # this method is used when running inference as a server, streaming mode
        # post a client payload unchanged to llama-server's OpenAI endpoint with
        # the stream flag on, and yield the raw SSE bytes as they arrive instead
        # of buffering the whole response. On any upstream failure it yields
        # nothing, so the caller can tell it apart from a clean-but-empty stream.
        url = "http://localhost:"+PORT+endpoint
        headers = { "Content-Type": "application/json" }
        print("sending raw payload to llama-server", endpoint)
        try:
            response = requests.post(url, json=req, headers=headers, stream=True)
        except requests.RequestException as e:
            print("WARNING: request failed ("+str(e)+")")
            return
        if str(response.status_code)[0] != "2":
            print("WARNING: llama-server returned status "+str(response.status_code))
            return
        try:
            # iter_content honors the upstream chunk boundaries, so the SSE
            # events are relayed unchanged and in real time
            for chunk in response.iter_content(chunk_size=None):
                if chunk:
                    yield chunk
        finally:
            response.close()

class AsyncScriptRunner:
    def __init__(self, script_path, *args, env=None, notify_event=None):
        self.script_path = script_path
        self.args = args
        self.env = env or {}
        self.process = None
        self.stdout_thread = None
        self.stderr_thread = None
        self.wait_event = threading.Event()  # Event to signal when text is found
        self.notify_event = notify_event     # extra event to signal the shared mem thread
        self.trigger_text = None

    def _read_stream(self, stream, name):
        """Read a stream line by line."""
        for line in iter(stream.readline, ''):
            if line:
                line = line.strip()
                print(f"[{name}] {line}")
                # Check if the line contains the trigger text
                if self.trigger_text and self.trigger_text in line:
                    self.wait_event.set()
                    if self.notify_event:
                        self.notify_event.set()
        stream.close()

    def start(self, wait_for_text=None):
        """Start the script asynchronously."""
        self.trigger_text = wait_for_text

        creationflags = 0
        preexec_fn = None
        if os.name != 'nt':  # Unix
            preexec_fn = os.setsid
        else:
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        self.process = subprocess.Popen(
            [self.script_path, *self.args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",   # llama-server logs contain non-UTF8 bytes; a
                                # strict decode kills the reader thread, the
                                # pipe fills and the server deadlocks
            bufsize=1,
            universal_newlines=True,
            preexec_fn=preexec_fn,
            creationflags=creationflags,
            env={**os.environ, **self.env}
        )

        # Start threads to read stdout and stderr
        self.stdout_thread = threading.Thread(target=self._read_stream, args=(self.process.stdout, "stdout"))
        self.stderr_thread = threading.Thread(target=self._read_stream, args=(self.process.stderr, "stderr"))

        self.stdout_thread.start()
        self.stderr_thread.start()

        print("Script started asynchronously.")

        # If wait_for_text is set, block main thread until text appears
        if wait_for_text:
            print(f"Waiting for output containing: '{wait_for_text}' ...")
            self.wait_event.wait()
            print(f"Detected '{wait_for_text}' in output, main thread resumes.")

    def stop(self):
        """Terminate the script safely."""
        if self.process:
            print("Stopping script...")
            try:
                if os.name != 'nt':  # Unix
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                else:  # Windows
                    self.process.send_signal(signal.CTRL_BREAK_EVENT)
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print("Process did not terminate, killing it...")
                self.process.kill()
            finally:
                self.stdout_thread.join()
                self.stderr_thread.join()
                print("Script stopped.")
 
def initLlamacpp(llamacppdir, activsHandler, modnom):
    # toujours nettoyer les semaphores precedentes avant de relancer llamacpp et SharedMem
    print("removing semaphores0")
    os.system('rm -f /dev/shm/sem.py2c_sem')
    os.system('rm -f /dev/shm/sem.c2py_sem')

    # set once llama.cpp prints the listening text: then SharedMem switches
    # from the dummy handler to the real one
    listening_event = threading.Event()

    sm = SharedMem(activsHandler, listening_event)
    sm.start()
    # respect a CPU quota: llama.cpp otherwise spawns one thread per physical
    # core of the node, which is catastrophic when the job only owns a few CPUs
    extra = []
    nt = os.environ.get("LLAMA_THREADS")
    if nt:
        extra = ["--threads", nt, "--threads-batch", nt]
    srv = llamacppdir + "/build/bin/llama-server"
    srv_args = ["-m", modnom, "--no-ui", "--no-warmup", "--ctx-size", "30000",
                "--cache-ram", "0", "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0", "--port", PORT, *extra,
                *build_opts(modnom)]
    if os.environ.get("LLAMA_GDB"):
        # diagnostic mode: run llama-server under gdb and print a backtrace
        runner = AsyncScriptRunner("gdb", "-batch", "-ex", "run", "-ex", "bt",
                                   "--args", srv, *srv_args,
                                   notify_event=listening_event)
    else:
        runner = AsyncScriptRunner(srv, *srv_args, notify_event=listening_event)
    # llama.cpp does not print "all slots are idle" with --no-warmup; it prints
    # "llama_server: listening on http://..." when it is really ready. While
    # waiting we keep the SharedMem thread running, so any activations that
    # llama.cpp sends during its own warmup or from a previous run are still
    # captured (and discarded by activsHandler) instead of blocking llama.cpp.
    runner.start(wait_for_text="llama_server: listening on http://")
    print("python main thread continues")
    time.sleep(1)
    return sm, runner

class ActivsSaver:
    # streams each activation tensor to disk as its own gzip-compressed chunk,
    # so only one tensor is ever held in RAM at a time.
    # on-disk format per chunk:
    #   int32 ndim, int32[ndim] shape, int32 len(name), bytes name, int64 len(compressed), gzip bytes
    def __init__(self, outfile):
        self.outfile = outfile
        self.n = 0
        self.f = open(outfile, "ab")

    def save_one(self, actbig, node_name=""):
        shape = np.asarray(actbig.shape, dtype=np.int32)
        name_bytes = node_name.encode('ascii', errors='replace')
        comp = gzip.compress(np.ascontiguousarray(actbig, dtype=np.float32).tobytes())
        self.f.write(np.array([len(shape)], dtype=np.int32).tobytes())
        self.f.write(shape.tobytes())
        self.f.write(np.array([len(name_bytes)], dtype=np.int32).tobytes())
        self.f.write(name_bytes)
        self.f.write(np.array([len(comp)], dtype=np.int64).tobytes())
        self.f.write(comp)
        self.f.flush()
        self.n += 1

    def close(self):
        self.f.close()
        print("saved "+str(self.n)+" activations to "+self.outfile)

def load_activs(infile):
    # reads back the chunks written by ActivsSaver, in order
    activs = []
    names = []
    with open(infile, "rb") as f:
        while True:
            head = f.read(4)
            if len(head) == 0: break
            ndim = np.frombuffer(head, dtype=np.int32).item()
            shape = np.frombuffer(f.read(4*ndim), dtype=np.int32).tolist()
            namelen = np.frombuffer(f.read(4), dtype=np.int32).item()
            name = f.read(namelen).decode('ascii', errors='replace')
            names.append(name)
            nbytes = np.frombuffer(f.read(8), dtype=np.int64).item()
            data = np.frombuffer(gzip.decompress(f.read(nbytes)), dtype=np.float32)
            data = data.reshape(shape)
            activs.append(data)
    return activs, names

def saveActivations(prompts_file, modnom):
    class ActivsHandler:
        def __init__(self, outfile):
            # the real activs handler only runs after llama.cpp is listening,
            # so the dummy activations captured during startup are not saved
            self.processed_once = threading.Event()
            self.n = 0
            self.outfile = outfile
            self.saver = ActivsSaver(outfile)

        def processActivations(self, actbig, i, node_name=""):
            self.n += 1
            if actbig.shape[0]>0:
                print("saving activation "+str(i)+" shape="+str(actbig.shape)+" node="+node_name)
                self.saver.save_one(actbig, node_name)
                self.processed_once.set()
            else:
                print("WARNING: do not save activations "+str(actbig.shape))
            return None # do not modify activations

        def save(self):
            self.saver.close()

    with open(prompts_file) as f:
        prompts = [line.rstrip('\n') for line in f if line.strip()]
        prompts = ['\n'.join(prompts)]
        print("promptlen",len(prompts),len(prompts[0]))

    outfile = os.path.splitext(os.path.basename(prompts_file))[0] + "_activs.npz"
    handler = ActivsHandler(outfile)
    # WARNING: the last element MUST BE the last layer, just before the
    # unembedding matrix, ie. after the last global norm
    sharedRAM, procCPP = initLlamacpp("./", handler, modnom)

    print("Triggering rollouts to get activations...")
    # for is useless: file is a single prompt
    for utt in prompts:
        print("Prompt:", utt)
        s=sharedRAM.rollout_gen(utt)
        if not s==None:
            print("GEN",s[0])
            print("TOKGEN",s[1])
        time.sleep(1)

    print("Waiting for activations to be processed...")
    processed = handler.processed_once.wait(timeout=10) # Wait for 10 seconds max
    if not processed: print("Warning: Timed out waiting for activations.")

    print("Stopping llama.cpp process...")
    procCPP.stop()
    print("Waiting for SharedMem thread to finish...")
    sharedRAM.stopped.set()
    sharedRAM.join(timeout=10)
    handler.save()

class LadderHandler:
    # runs each pair of connected-layer activations through
    # the MLP trained by train.py, and reinjects the transformed norm activation
    # back into llama.cpp. Reimplements the test-time forward of the MLP in numpy
    # (keys are row-normalized, gate = raw cosine: dense, NO relu/threshold) so
    # we only need the saved state dict in mlp.pt, not the nn.Module class.
    # The threshold machinery (relu(sim-thr)) was removed: it was never seen in
    # training (train's forward is dense vals(sim)), with thr=0.8 it would
    # silence the ladder entirely, and thr=-1 injected a huge untrained constant.
    def __init__(self, mlpfile):
        import torch
        state = torch.load(mlpfile, map_location="cpu", weights_only=False)
        self.arch = state.get("arch", "gated") if isinstance(state, dict) else "gated"
        # optional trace of every (X, bias) pair the handler computes, for the
        # offline-vs-served unit check (xp8_serve_check.py): one record =
        # (2*ne0 + ne0) float32 values appended in order.
        self.dump = os.environ.get("LADDER_DUMP") or None
        self.n = 0
        if self.arch == "mlp2":
            # ladder v2 (bot_train.py / xp8_train.py): bias = ((X-mu)@P/sc)@W2+b2.
            # EVERY constant (mu, P, sc, W2, b2, nl) comes from the checkpoint.
            self.mu = np.ascontiguousarray(np.asarray(state["mu"], dtype=np.float32))
            self.P = np.ascontiguousarray(np.asarray(state["P"], dtype=np.float32))
            self.sc = np.ascontiguousarray(np.asarray(state["sc"], dtype=np.float32))
            self.W2 = np.ascontiguousarray(np.asarray(state["W2"], dtype=np.float32))
            self.b2 = np.ascontiguousarray(np.asarray(state["b2"], dtype=np.float32))
            self.nl = str(state.get("nl", "none"))
            print("ladder v2 (mlp2): r_in=%d nl=%s W2=%s nlayers=%d"
                  % (self.P.shape[1], self.nl, self.W2.shape, nlayers))
            return
        state.pop("thr", None)  # threshold removed: test == train (dense cosine gate)
        keys = state["keys.weight"].numpy().astype(np.float32)        # (dhid, din)
        self.vals_w = state["vals.weight"].numpy().astype(np.float32) # (hdim, dhid)
        # vals is a nn.Linear, so its forward also adds the bias
        self.vals_b = state["vals.bias"].numpy().astype(np.float32) if "vals.bias" in state else None
        # note: keys.bias, when present, is ignored because MLP.forward only
        # reads self.keys.weight (it never calls keys(x) as a layer)
        # row-normalize the stored key directions (see MLP.forward)
        self.keys_w = keys / np.linalg.norm(keys, axis=1, keepdims=True)
        self.n = 0

    def processActivations(self, actbig, i, node_name=""):
        # the MLP only accepts a single vector per layer: whatever the size of
        # the incoming prefill ubatch, only the last-token hidden vector (the
        # one llama-server actually samples) is fed to the MLP.
        actbig = np.asarray(actbig, dtype=np.float32)
        last = np.ascontiguousarray(actbig[-1])   # (ne0,) last-token vector

        if node_name==layers[-2]:
            self.prev = last.copy()
            return None
        if node_name!=layers[-1]: return None
 
        # concatenate the two single last-token vectors (2*ne0)
        X = np.ascontiguousarray(np.concatenate([self.prev, last]), dtype=np.float32)
        if getattr(self, "arch", "gated") == "mlp2":
            c = (X - self.mu) @ self.P / self.sc            # whitened PCA coords
            if self.nl == "none":
                h = c
            elif self.nl == "relu":
                h = np.maximum(c, 0.0)
            else:
                h = np.concatenate([np.maximum(c, 0.0), np.maximum(-c, 0.0)])
            bias = np.ascontiguousarray(h @ self.W2 + self.b2)   # (hdim,)
            if self.dump:
                with open(self.dump, "ab") as fd:
                    np.concatenate([X, bias]).astype(np.float32).tofile(fd)
        else:
            xn = X / np.linalg.norm(X)                 # (2*ne0,)
            sim = xn @ self.keys_w.T                   # (dhid,)
            gate = sim                                 # exact trained function: dense cosine gate
            bias = gate @ self.vals_w.T                # (hdim,)
            if self.vals_b is not None: bias = bias + self.vals_b
        out = last + bias                          # (ne0,)
        self.prev = None
        self.n += 1
        bias_norm = np.linalg.norm(bias)
        orig_norm = np.linalg.norm(last)
        print("ladder applied to layer pair "+str(self.n)+" shape="+str(actbig.shape)+
              " bias_norm="+str(bias_norm)+" orig_norm="+str(orig_norm))
        # return the full activation with only the last-token row modified so the
        # shared-memory reinjection (write_last_token) stays unchanged
        y = actbig.copy()
        y[-1] = out.astype(np.float32)
        return y

    def reset(self):
        self.prev = None


class SeqLadderHandler:
    # runs the richer mini-transformer ladder (seq_ladder.SeqLadder: 2 layers of
    # causal self-attention + cross-attention to the LLM rows, MLP, residuals)
    # in python/torch, one time step at a time with KV caches.
    # Device: SEQLADDER_DEVICE (default "cpu"; set to "cuda" to run the ladder
    # on the same GPU as llama-server).  A CPU step of this tiny model takes
    # ~16 ms on a quiet node but can become >1 s on a heavily shared node, which
    # makes the whole rollout 50-100x slower; the GPU path removes that
    # dependency (the ladder is only 20M params, it fits next to llama-server).
    # The state dict saved by seq_ladder.save_ladder() is a dict with "cfg" and
    # "state", which distinguishes it from the legacy MLP state dict.
    # The ladder is NOT folded into the ggml graph: llama-server stays plain and
    # every forward pass is intercepted through shared memory as before.
    def __init__(self, mlpfile, ckpt=None):
        import torch
        sys.path.insert(0, os.environ.get("LADDER_DIR", os.getcwd()))
        from seq_ladder import SeqLadder, SeqLadderState
        self.torch = torch
        self.SeqLadderState = SeqLadderState
        self.device = os.environ.get("SEQLADDER_DEVICE", "cpu")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            print("SEQLADDER_DEVICE=" + self.device +
                  " but CUDA is unavailable -> falling back to cpu", flush=True)
            self.device = "cpu"
        ckpt = ckpt if ckpt is not None else torch.load(mlpfile, map_location="cpu")
        self.ladder = SeqLadder(**ckpt["cfg"])
        self.ladder.load_state_dict(ckpt["state"])
        self.ladder.to(self.device)
        self.ladder.eval()
        self.state = None
        self.prev = None
        self.n = 0
        self.verbose = os.environ.get("SEQLADDER_VERBOSE", "0") != "0"
        print("seq ladder loaded: cfg=" + str(self.ladder.cfg) +
              " device=" + self.device, flush=True)

    def reset(self):
        self.state = None
        self.prev = None

    def processActivations(self, actbig, i, node_name=""):
        actbig = np.asarray(actbig, dtype=np.float32)

        if node_name == layers[-2]:
            # keep ALL rows of the l_out-19 ubatch (the whole prompt on the
            # prefill, a single row on each decode step): the ladder must
            # attend over the question, not only over the last prompt token.
            self.prev = actbig.copy()
            return None
        if node_name != layers[-1]:
            return None
        if self.prev is None:
            return None

        # serveOpenAI calls reset() before EVERY relayed rollout, so a fresh
        # state is created on the first ubatch of the request.  A prompt may
        # be split into several prefill ubatches (typically n-4 then 4): they
        # are CONTINUATIONS of the same sequence, so only reset when the state
        # is None (after reset()); every ubatch then appends its rows to the
        # KV caches, exactly like the training forward over the full sequence.
        if self.state is None:
            self.state = self.SeqLadderState(self.ladder)
        T = actbig.shape[0]
        bias = None
        with self.torch.no_grad():
            # move the whole ubatch to the ladder device in one H2D copy, then
            # feed the rows one time step at a time (KV caches stay on device)
            prev_t = self.torch.from_numpy(
                np.ascontiguousarray(self.prev)).to(self.device)
            act_t = self.torch.from_numpy(
                np.ascontiguousarray(actbig)).to(self.device)
            for j in range(T):
                bias = self.ladder.step(prev_t[j], act_t[j], self.state)
        bias_np = bias.detach().to("cpu").numpy()
        # inject the bias at the LAST row of this ubatch: for a prefill
        # continuation the earlier rows' logits are discarded, but the last
        # row of the final prefill ubatch predicts the first generated token.
        y = actbig.copy()
        y[-1] = (actbig[-1] + bias_np).astype(np.float32)
        self.prev = None
        self.n += T
        if self.verbose:
            print("seq ladder ubatch " + str(T) + " rows, bias_norm=" +
                  str(float(np.linalg.norm(bias_np))), flush=True)
        return y


def make_handler(ladder_file, activs_outfile):
    # pick the handler from the checkpoint format: {"cfg","state"} -> the new
    # seq ladder; anything else -> the legacy gated-MLP ladder.
    if os.environ.get("LADDER_CPP") or os.environ.get("LADDER_GRAPH"):
        print("cppladder: ladder active natively in C++ -> python handler skipped",
              flush=True)
        base = NoopHandler()
    elif ladder_file is None:
        base = NoopHandler()
    else:
        import torch
        try:
            ckpt = torch.load(ladder_file, map_location="cpu")
        except Exception:
            ckpt = None
        if isinstance(ckpt, dict) and "cfg" in ckpt and "state" in ckpt:
            base = SeqLadderHandler(ladder_file, ckpt)
        else:
            base = LadderHandler(ladder_file)
    return SaveActivsHandler(base, activs_outfile) if activs_outfile else base


def runLadderOnFile(prompts_file, mlpfile, modnom):
    handler = LadderHandler(mlpfile)
    sharedRAM, procCPP = initLlamacpp("./", handler, modnom)

    with open(prompts_file) as f:
        prompts = [line.rstrip('\n') for line in f if line.strip()]
        prompts = ['\n'.join(prompts)]
        print("promptlen", len(prompts), len(prompts[0]))

    print("Triggering rollouts with ladder MLP...")
    for utt in prompts:
        print("Prompt:", utt)
        s = sharedRAM.rollout_gen(utt)
        if not s == None:
            print("GEN", s[0])
            print("TOKGEN", s[1])
        time.sleep(1)

    print("Waiting for activations to be processed...")
    time.sleep(2)

    print("Stopping llama.cpp process...")
    procCPP.stop()
    print("Waiting for SharedMem thread to finish...")
    sharedRAM.stopped.set()
    sharedRAM.join(timeout=10)


def injectTokenAct(prompts_file, token_index, modnom):
    # read only the embedding of a single token from the unembedding matrix
    # that this program saved earlier (run it with SAVE_EMB to produce
    # detembeds.bin/detembeds.dims), without loading the whole matrix in RAM
    with open("detembeds.dims") as f:
        ne3 = int(f.readline().strip())
        ne2 = int(f.readline().strip())
        ne1 = int(f.readline().strip())
        ne0 = int(f.readline().strip())
    if token_index >= ne1:
        print("ERROR token index " + str(token_index) + " out of range (vocab=" + str(ne1) + ")")
        return
    with open("detembeds.bin", "rb") as f:
        # output.weight is [ne1 rows, ne0 cols], so row token_index starts here
        f.seek(token_index * ne0 * 4)
        emb = np.frombuffer(f.read(ne0 * 4), dtype=np.float32).copy()
    print("loaded embedding for token " + str(token_index) + " dim=" + str(len(emb)))

    class ActivsInjector:
        # overwrites the last connected layer with the target embedding during
        # the prefill only, so the model is forced to generate the target token
        def __init__(self, emb):
            self.emb = emb
            self.injected = False

        def processActivations(self, actbig, i, node_name=""):
            # identify the last layer by node name: SharedMem always passes
            # i=0, so the positional index cannot be used to spot the layer
            if not self.injected and node_name == layers[-1]:
                print("injecting target embedding at last layer (prefill) shape=" + str(actbig.shape))
                self.injected = True
                print("injected vector first 5 values:", self.emb[:5])
                return np.broadcast_to(self.emb, actbig.shape).copy()
            return None # do not modify activations

    handler = ActivsInjector(emb)
    sharedRAM, procCPP = initLlamacpp("./", handler, modnom)
 
    with open(prompts_file) as f:
        prompts = [line.rstrip('\n') for line in f if line.strip()]
        prompts = ['\n'.join(prompts)]
        print("promptlen",len(prompts),len(prompts[0]))

    print("Triggering rollouts with injected embedding...")
    for utt in prompts:
        print("Prompt:", utt)
        s = sharedRAM.rollout_gen(utt)
        if not s == None:
            print("GEN", s[0])
            print("TOKGEN", s[1])
        time.sleep(1)

    print("Waiting for activations to be processed...")
    time.sleep(2)

    print("Stopping llama.cpp process...")
    procCPP.stop()
    print("Waiting for SharedMem thread to finish...")
    sharedRAM.stopped.set()
    sharedRAM.join(timeout=10)

class NoopHandler:
    # pass activations through unmodified (used when serving without a ladder)
    def processActivations(self, actbig, i, node_name=""):
        return None

    def reset(self):
        pass

class SaveActivsHandler:
    # wraps any handler and additionally streams every activation to disk in the
    # same on-disk format as ActivsSaver, so serving also produces an activations file
    def __init__(self, inner, outfile):
        self.inner = inner
        self.saver = ActivsSaver(outfile)

    def processActivations(self, actbig, i, node_name=""):
        if actbig.shape[0] > 0:
            self.saver.save_one(actbig, node_name)
        return self.inner.processActivations(actbig, i, node_name)

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def close(self):
        self.saver.close()

def serveOpenAI(modnom, ladder_file=None, host="127.0.0.1", port=8258, activs_outfile=None):
    # serve a local minimal OpenAI-compatible endpoint on the given LLM,
    # modified by the ladder MLP when one is given; when activs_outfile is set,
    # every activation is also saved to disk just like saveActivations does
    # cppladder (LADDER_CPP / LADDER_GRAPH) runs natively in llama-server; the
    # legacy gated-MLP and the new seq ladder both run in python via shared memory
    handler = make_handler(ladder_file, activs_outfile)
    sharedRAM, procCPP = initLlamacpp("./", handler, modnom)

    import json
    import http.server
    model_name = modnom.rsplit("/", 1)[-1]
    # llama.cpp runs with a single slot; serialize the rollouts so the ladder
    # pairing never sees interleaved activations from concurrent requests
    serial = threading.Lock()

    class OpenAIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _req(self):
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length)) if length else {}

        def do_GET(self):
            if self.path == "/v1/models":
                self._send(200, {"object": "list",
                                 "data": [{"id": model_name, "object": "model",
                                           "created": int(time.time()), "owned_by": "xllamacpp"}]})
            elif self.path == "/tokenizer_info":
                # Remote-tokenizer endpoint: let the lm-evaluation-harness use
                # llama.cpp's own tokenizer instead of importing transformers.
                try:
                    r = requests.get("http://localhost:"+PORT+"/props",
                                     headers={"Content-Type": "application/json"}, timeout=30)
                    p = r.json()
                    self._send(200, {
                        "eos_token": p.get("eos_token"),
                        "bos_token": p.get("bos_token"),
                        "pad_token": p.get("pad_token") or p.get("bos_token"),
                        "chat_template": p.get("chat_template"),
                    })
                except Exception as e:
                    self._send(500, {"error": {"message": "tokenizer_info failed: "+str(e)}})
            else:
                self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            if self.path == "/shutdown":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"Shutting down\n")
                # shutdown() must not be called from the serving thread
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            if self.path == "/tokenize":
                req = self._req()
                content = req.get("prompt", req.get("content", ""))
                add = bool(req.get("add_special_tokens", False))
                r = requests.post("http://localhost:"+PORT+"/tokenize",
                                  json={"content": content, "add_special": add,
                                        "parse_special": False},
                                  headers={"Content-Type": "application/json"}, timeout=30)
                self._send(200, {"tokens": r.json().get("tokens", [])})
                return

            if self.path == "/detokenize":
                req = self._req()
                toks = req.get("tokens", [])
                r = requests.post("http://localhost:"+PORT+"/detokenize",
                                  json={"tokens": toks},
                                  headers={"Content-Type": "application/json"}, timeout=30)
                self._send(200, {"prompt": r.json().get("content", "")})
                return

            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                return

            req = self._req()
            # print("DEBUG full prompt",str(req))
            with serial:
                # every rollout starts a fresh sequence: clear the ladder KV caches
                if hasattr(handler, "reset"):
                    handler.reset()
                # relay the client payload as-is to llama-server's OpenAI endpoint.
                # llama.cpp understands the OpenAI chat/completion format natively,
                # so we forward the json unchanged instead of reconstructing it here
                # The ladder MLP still transforms every activation during the
                # rollout, because the shared-memory hook fires on the Llama forward
                # pass regardless of which llama-server endpoint serves the request.
                if 'messages' in req:
                    print("XLLAMASERVERCHAT",req['messages'])
                    endpoint = "/v1/chat/completions"
                elif 'prompt' in req:
                    print("XLLAMASERVERCOMPL",req['prompt'])
                    endpoint = "/v1/completions"
                else:
                    self._send(500, {"error": {"message": "invalid payload: no 'messages' or 'prompt'",
                                               "type": "invalid_request_error"}})
                    return
                if req.get("stream", False):
                    # llama-server replies in SSE, token by token; relay the
                    # stream to the client progressively instead of buffering
                    # the whole response (which would mis-parse as JSON below)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    got_chunk = False
                    for chunk in sharedRAM.raw_rollout_stream(req, endpoint):
                        got_chunk = True
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    if not got_chunk:
                        # upstream failed before any SSE byte: send the error
                        # as an SSE event, since the 200 headers are already out
                        err = "data: {\"error\":{\"message\":\"llama.cpp rollout failed\",\"type\":\"server_error\"}}\n\n"
                        self.wfile.write(err.encode())
                        self.wfile.flush()
                    # the SSE body has no Content-Length/chunked framing, so its
                    # only terminator is connection close; close it so the caller
                    # unambiguously sees the end of the stream after [DONE]
                    self.close_connection = True
                    return
                res = sharedRAM.raw_rollout(req, endpoint)
                if res is None:
                    self._send(500, {"error": {"message": "llama.cpp rollout failed", "type": "server_error"}})
                    return
                print("llama-server returned:", res)
                self._send(200, res)

    server = http.server.ThreadingHTTPServer((host, port), OpenAIHandler)
    print("OpenAI endpoint on http://"+host+":"+str(port)+"/v1 (model "+model_name+")")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("Stopping llama.cpp process...")
        procCPP.stop()
        sharedRAM.stopped.set()
        sharedRAM.join(timeout=10)
        if isinstance(handler, SaveActivsHandler):
            handler.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="llama.cpp latent activation rollout")
    parser.add_argument("--prompts", type=str, default=None,
                        help="file with the prompt; omit to serve a local OpenAI endpoint")
    parser.add_argument("--model", type=str, required=True,
                        help="path to the .gguf model file")
    parser.add_argument("--inject_token", type=float, default=None,
                        help="load detembeds.bin and inject the embedding of this "
                             "token into the last layer at the prefill step; a float "
                             "is truncated to an int")
    parser.add_argument("--ladder", type=str, default=None,
                        help="file with the MLP trained by train.py (e.g. mlp.pt); "
                             "transform each non-dummy activation through it and "
                             "reinject the output into llama.cpp")
    parser.add_argument("--host", type=str, default="127.0.0.1",
                        help="bind address of the OpenAI endpoint")
    parser.add_argument("--port", type=int, default=8258,
                        help="port of the OpenAI endpoint")
    parser.add_argument("--serve", action="store_true",
                        help="serve the OpenAI endpoint even when --prompts is given")
    parser.add_argument("--activs", type=str, default=None,
                        help="while serving, save the latents to this file "
                             "(same on-disk format as saveActivations)")
    args = parser.parse_args()
    if args.prompts is None or args.serve:
        # no prompt file: serve the given LLM (plus the ladder when given)
        serveOpenAI(args.model, args.ladder, args.host, args.port, activs_outfile=args.activs)
    elif args.ladder is not None:
        runLadderOnFile(args.prompts, args.ladder, args.model)
    elif args.inject_token is None:
        # without arg: save activations to <prompts>_activs.npz
        saveActivations(args.prompts, args.model)
    else:
        injectTokenAct(args.prompts, int(args.inject_token), args.model)

