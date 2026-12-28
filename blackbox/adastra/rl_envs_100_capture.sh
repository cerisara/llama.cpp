#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 00:40:00
#SBATCH --array=0-3%2
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/rl_envs_100_capture_%A_%a.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
SHARD=${SLURM_ARRAY_TASK_ID:-0}
export BB_BASE=$BASE
export BB_XP=$XP
export BB_RL_TESTDIR=$XP/data/rl_envs_100_part${SHARD}
export BB_STATIC=$XP/data/nemo95b.static.npz
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export BB_BIN=$BASE/llama_new/build/bin/llama-server
export TMPDIR=$BB_RL_TESTDIR/tmp
rm -rf "$BB_RL_TESTDIR"
mkdir -p $BB_RL_TESTDIR $TMPDIR
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
echo "=== 100-ENV CAPTURE SHARD $SHARD JOB $SLURM_JOB_ID host=$(hostname) start=$(date +%T) ==="
cd $BASE/bb_xp
PYGPU=$XP/venvs_bb_rocm/bin/python3
# First 20 envs are already captured in rl_envs_long (seed 0..19); capture
# one quarter (20 environments) of the 80 new scaled environments per shard.
ENVS=$($PYGPU - <<'PY'
import os
from blackbox.environments import list_environments
names = list_environments()[20:]
shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
print(",".join(names[shard * 20:(shard + 1) * 20]))
PY
)
SEED=$((20 + SHARD * 20))
echo "[shard $SHARD] seed=$SEED envs=$ENVS"
$PYGPU rl_envs_adastra.py capture --envs "$ENVS" --seed "$SEED" \
    --threads 8 --ctx 32768 --noise-scale 1.0
RC=$?
if [ $RC -ne 0 ]; then
  echo "100-env capture shard $SHARD FAILED rc=$RC"
  tail -80 $BB_RL_TESTDIR/server.log 2>/dev/null || true
  exit $RC
fi
echo "=== capture summary shard $SHARD ==="
cat $BB_RL_TESTDIR/rl_envs_capture.json
echo "=== END $(date +%T) ==="
