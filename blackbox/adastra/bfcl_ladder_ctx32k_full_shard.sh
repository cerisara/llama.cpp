#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 12:00:00
#SBATCH --array=0-23
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/bfcl_ladder_ctx32k_full_shard_%A_%a.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_BASE=$BASE
export BB_XP=$XP
export BB_ROOT=$BASE/bb_xp
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export BB_STATIC=$XP/data/nemo95b.static.npz
export BB_LADDER=$XP/data/rl_envs_100_ctx32k_lr1e6/ladder_rl_envs.pt
export BB_BIN=$BASE/llama_new/build/bin/llama-server
export TMPDIR=/lus/home/CT10/cad18201/ccerisara/bfcl/tmp
mkdir -p $TMPDIR
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
BF=/lus/home/CT10/cad18201/ccerisara/bfcl
PROJ=$BF/project_ladder_ctx32k_full_shard${SHARD}
rm -rf "$PROJ"
echo "=== CTX32K FULL SHARD $SHARD JOB $SLURM_JOB_ID host=$(hostname) start=$(date +%T) ==="
cd $BASE/bb_xp
PY=$XP/venvs_bb_rocm/bin/python3
$PY /lus/home/CT10/cad18201/ccerisara/bfcl/bfcl_ladder_adastra.py \
    --project-root "$PROJ" \
    --ids-file "$BF/bfcl_full_shard_${SHARD}.json" \
    --categories irrelevance,multi_turn --partial-eval --allow-overwrite \
    --ctx 131072 --parallel 1 --threads 8 --predict 2048 \
    --health-timeout 3600 --device cuda
RC=$?
echo "=== SHARD $SHARD RC=$RC requests=$(wc -l < "$PROJ/ladder_requests.jsonl" 2>/dev/null || echo 0) ==="
grep -hE "Multi Turn Overall Acc|Non-Live Overall Acc|Overall Acc" "$PROJ"/score/*.csv 2>/dev/null | head -5 || true
echo "=== END $(date +%T) ==="
