#!/bin/bash
#SBATCH -A cad18201
#SBATCH -C MI250
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --threads-per-core=1
#SBATCH -t 0:30:00
#SBATCH -o /lus/home/CT10/cad18201/ccerisara/xp/data/slurm_1gpu_%j.out
set -u
BASE=/lus/home/PERSO/grp_ccerisara/ccerisara
XP=/lus/home/CT10/cad18201/ccerisara/xp
export BB_TESTDIR=$XP/data
export TMPDIR=$BB_TESTDIR/tmp1gpu
mkdir -p $TMPDIR
rm -rf $TMPDIR/blackbox_ladder_*
# NOTE: do NOT set HIP_VISIBLE_DEVICES to a physical GPU id: Slurm does not set
# it here and overriding with "4" hides every device (llama.cpp then falls back
# to CPU). The allocation size (-c 8 tpc=1 = 1/8 node) is what limits us to 1 GPU.
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH=$BASE/llama_new/build/bin:/opt/rocm-7.2.0/lib:${LD_LIBRARY_PATH:-}
echo "=== JOB $SLURM_JOB_ID host=$(hostname) gpus=$SLURM_JOB_GPUS start=$(date +%T) ==="
rocm-smi --showproductname 2>/dev/null | grep -c Instinct | sed 's/^/rocm-smi_visible_packages=/'
cd $BASE/bb_xp
PYCPU=$BASE/venvs/bb_cpu/bin/python3
PYGPU=$XP/venvs_bb_rocm/bin/python3
$PYGPU -c 'import torch;print("torch",torch.__version__,"hip",torch.version.hip,"visible_devs",torch.cuda.device_count())'
for st in capture server plain; do
  echo "=== STAGE $st $(date +%T) ==="
  $PYCPU run_ladder_adastra.py $st --threads 8 --tag _1gpu || echo "STAGE $st FAILED rc=$?"
done
echo "=== STAGE decode head+ladder on CPU $(date +%T) ==="
$PYCPU run_ladder_adastra.py decode --threads 8 --device cpu --tag _1gpu --ckpt $BB_TESTDIR/ladder9b.pt || echo "decode cpu FAILED"
echo "=== STAGE train ladder on GPU $(date +%T) ==="
$PYGPU run_ladder_adastra.py train --threads 8 --epochs 140 --device cuda --tag _1gpu_gpu --ckpt $BB_TESTDIR/ladder9b_1gpu_gpu.pt || echo "train gpu FAILED"
echo "=== STAGE decode head+ladder on GPU $(date +%T) ==="
$PYGPU run_ladder_adastra.py decode --threads 8 --device cuda --tag _1gpu_gpu --ckpt $BB_TESTDIR/ladder9b_1gpu_gpu.pt || echo "decode gpu FAILED"
echo "=== llama device evidence ==="
grep -hoiE "failed to initialize ROCm[^\"]*|offloaded [0-9]+/[0-9]+ layers to GPU|RR[0-9]+ - ROCm[0-9]+|device[0-9]+ = ROCm[0-9]+" $TMPDIR/blackbox_ladder_*/server.log 2>/dev/null | sort | uniq -c | head -12
grep -h "prompt eval time\|eval time =" $TMPDIR/blackbox_ladder_*/server.log 2>/dev/null | tail -4
echo "=== END $(date +%T) ==="
