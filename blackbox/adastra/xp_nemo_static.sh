#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C GENOA
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=120G
#SBATCH -t 0:45:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/nemo_static_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_TESTDIR=$XP/data
export BB_NAME=nemo95b
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $BASE/bb_xp
echo "=== JOB $SLURM_JOB_ID host=$(hostname) cpus=${SLURM_CPUS_ON_PROC:-?} mem=${SLURM_MEM_PER_NODE:-?} start=$(date +%T)"
/usr/bin/time -v $BASE/venvs/bb_cpu/bin/python3 run_ladder_adastra.py static --threads 8 2>&1 | tail -40
echo "=== END $(date +%T)"; ls -l $BB_TESTDIR/nemo95b.static.npz 2>/dev/null
