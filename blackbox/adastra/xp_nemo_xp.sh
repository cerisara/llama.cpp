#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH --mem=30G
#SBATCH -t 1:30:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/nemo_xp_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_TESTDIR=$XP/data
export BB_NAME=nemo95b
export BB_MODEL=/lus/home/CT10/cad18201/ccerisara/ggufs/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
export BB_HEALTH_TIMEOUT=2400 BB_REQ_TIMEOUT=1800
export TMPDIR=$BB_TESTDIR/tmpnemo
mkdir -p $TMPDIR
rm -rf $TMPDIR/blackbox_ladder_*
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
echo "=== JOB $SLURM_JOB_ID host=$(hostname) gpus=${SLURM_JOB_GPUS:-none} start=$(date +%T)"
cd $BASE/bb_xp
PYGPU=$XP/venvs_bb_rocm/bin/python3
$PYGPU -c 'import torch;print("torch",torch.__version__,"hip",torch.version.hip,"visible_devs",torch.cuda.device_count())'
echo "=== STAGE xp (one server: capture + server + plain + train + decode) $(date +%T) ==="
$PYGPU run_ladder_adastra.py xp --threads 8 --epochs 140 --device cuda --tag _gpu \
    --ckpt $BB_TESTDIR/ladder_nemo95b_gpu.pt || echo "STAGE xp FAILED rc=$?"
echo "=== server evidence ==="
grep -hoiE "offloaded [0-9]+/[0-9]+ layers to GPU|model loaded|capture_ubatch: n=[0-9]+ tl=[0-9x]+ tn=[0-9x]+|no capture hook|tensor has no backend|prompt eval time =[^|]*|eval time =[^|]*" $TMPDIR/blackbox_ladder_*/server.log 2>/dev/null | sort | uniq -c | sort -rn | head -12
echo "=== END $(date +%T) ==="
ls -l $BB_TESTDIR | grep -E "nemo95b|option2|train_eval|vanilla" 
