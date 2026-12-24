#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 0:30:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/nemo_build_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
SRC=$BASE/llama_new/src/models/nemochonk.cpp
echo "=== JOB $SLURM_JOB_ID host=$(hostname) start=$(date +%T)"
cp -n $SRC $SRC.orig
python3 - <<'PY'
import re
p = "/lus/home/PERSO/grp_ccerisara/ccerisara/llama_new/src/models/nemochonk.cpp"
s = open(p).read()
if "NEMO_CAPTURE_FIX" in s:
    print("already patched")
else:
    a = """            cb(cap, "l_out_capture", il);
            res->t_capture_lout = cap;"""
    b = """            cb(cap, "l_out_capture", il);
            // NEMO_CAPTURE_FIX: nothing consumes cap, so the graph builder would
            // drop it and ggml_backend_sched_get_tensor_backend() returns NULL.
            ggml_set_output(cap);
            ggml_build_forward_expand(gf, cap);
            res->t_capture_lout = cap;"""
    assert a in s
    s = s.replace(a, b, 1)
    c = """    if (model.capture && !draft && res->t_capture_lout != nullptr) {
        // inline capture (CAPTURE_ACTIVS): result_norm (pre-ladder) + l_out-K
        res->t_capture_norm = x;
    }"""
    d = """    if (model.capture && !draft && res->t_capture_lout != nullptr) {
        // inline capture (CAPTURE_ACTIVS): result_norm (pre-ladder) + l_out-K
        // NEMO_CAPTURE_FIX: keep the full-row (uncropped) tensor in the graph.
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        res->t_capture_norm = x;
    }"""
    assert c in s
    s = s.replace(c, d, 1)
    open(p, "w").write(s)
    print("patched", p)
PY
grep -n "NEMO_CAPTURE_FIX" $SRC
module load rocm/7.2.0 2>/dev/null || true
export PATH=$BASE/venvs/bb_cpu/bin:/opt/rocm-7.2.0/bin:$PATH
export CMAKE_POLICY_VERSION_MINIMUM=3.5
which cmake; cmake --version | head -1
cd $BASE/llama_new/build
time cmake --build . --target llama-server -j 8 2>&1 | tail -15
ls -l $BASE/llama_new/build/bin/libllama.so
echo "=== END $(date +%T)"
