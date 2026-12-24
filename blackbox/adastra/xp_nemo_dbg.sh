#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 0:35:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/nemo_dbg_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_NAME=nemo95b
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export BB_BIN=$BASE/llama_new/build/bin/llama-server
export TMPDIR=$XP/data/tmpdbg
mkdir -p $TMPDIR
export OMP_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
cd $BASE/bb_xp
echo "=== JOB $SLURM_JOB_ID host=$(hostname) gpus=${SLURM_JOB_GPUS:-none} start=$(date +%T)"
$BASE/venvs/bb_cpu/bin/python3 dbg_capture.py 2>&1 | tail -60
echo "=== END $(date +%T)"
