#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 05:00:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/rl_envs_100_ctx32k_lr1e6_train_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_BASE=$BASE
export BB_XP=$XP
export BB_RL_TESTDIR=$XP/data/rl_envs_100_ctx32k_lr1e6
export BB_STATIC=$XP/data/nemo95b.static.npz
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export BB_BIN=$BASE/llama_new/build/bin/llama-server
export TMPDIR=$BB_RL_TESTDIR/tmp
mkdir -p $BB_RL_TESTDIR $TMPDIR
if [ ! -e $BB_RL_TESTDIR/rl_envs_rollouts.pkl ]; then
  ln -s $XP/data/rl_envs_100/rl_envs_rollouts.pkl $BB_RL_TESTDIR/rl_envs_rollouts.pkl
fi
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "=== 100-ENV TRAIN 32K-CTX LR1e-6 JOB $SLURM_JOB_ID host=$(hostname) start=$(date +%T) ==="
cd $BASE/bb_xp
PYGPU=$XP/venvs_bb_rocm/bin/python3
$PYGPU -c 'import torch; print("torch", torch.__version__, "hip", torch.version.hip, "visible_devs", torch.cuda.device_count())'
# Same 100-env captured rollouts (rl_envs_100/rl_envs_rollouts.pkl); only the
# training loop changes: full 32k context (no 8192 truncation), fp16 dense
# batch arrays, padded-token-budget micro-batches, head applied only to the
# last (state) row, and 10 uniformly spread step checkpoints.
$PYGPU rl_envs_adastra.py train --threads 8 --steps 600 --lr 1e-6 \
    --positions-per-env 1 --group-size 4 --top-m 16 --temperature 1.5 \
    --max-len 32768 --max-tokens-per-batch 65536 \
    --eval-every 100 --eval-max 4 --micro-batch 8 \
    --save-every 0 --n-saves 10 --device cuda
RC=$?
if [ $RC -ne 0 ]; then
  echo "100-env 32k train FAILED rc=$RC"
  exit $RC
fi
echo "=== artifacts ==="
ls -lh $BB_RL_TESTDIR/rl_envs_* $BB_RL_TESTDIR/ladder_rl_envs*.pt 2>/dev/null | tail -30
echo "=== END $(date +%T) ==="
