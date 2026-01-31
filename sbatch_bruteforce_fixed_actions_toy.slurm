#!/bin/bash
#SBATCH --job-name=toy_periodic
#SBATCH --partition=swarm_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=0
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ch5r24/slurm_logs/toy_periodic_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/toy_periodic_%A_%a.err
#SBATCH --array=0-2

cd /home/ch5r24/Research/Asynchronous_SGD || exit 1
source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

DATESTR=$(date +%Y-%m-%d)
RANDOM_ID=$RANDOM

# ========== 训练实验目录（必须改） ==========
TRAIN_LOGDIR=logs/ppo_toy2d_2025-12-20/exp_493151_0_07-04-48_13249   # <<< 改成你的真实路径

# ========== 周期长度 L（你想测的） ==========
L=1
N_EP=50
TOPK=20

# ========== 是否使用 top-M 缩小动作集合 ==========
USE_TOPM=0
TOPM=20

# ========== 日志目录 ==========
BF_ROOT=${TRAIN_LOGDIR}/periodic_L${L}_${DATESTR}
LOGDIR=${BF_ROOT}/exp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)_${RANDOM_ID}
mkdir -p "$LOGDIR"

SEED=$SLURM_ARRAY_TASK_ID

echo "=============================="
echo "Toy brute-force periodic sequence search (auto 1D/2D via env_config.json)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Seed0: ${SEED}"
echo "Train logdir: ${TRAIN_LOGDIR}"
echo "L: ${L}"
echo "N_EP: ${N_EP}"
echo "TOPK: ${TOPK}"
echo "LOGDIR: ${LOGDIR}"
echo "=============================="

CMD="python -m toy_examples.bruteforce_fixed_actions_toy \
  --logdir ${TRAIN_LOGDIR} \
  --L ${L} \
  --n_episodes ${N_EP} \
  --seed0 ${SEED} \
  --topk ${TOPK} \
  --out_json ${LOGDIR}/periodic_L${L}_seed${SEED}.json \
  --progress_every 1000"

if [ ${USE_TOPM} -eq 1 ]; then
  CMD="${CMD} --sort_actions_by_fixed_mean --subset_actions ${TOPM}"
fi

echo "Running: $CMD"
eval $CMD > "${LOGDIR}/periodic.log" 2>&1

echo "Done."
echo "Results saved to:"
echo "  ${LOGDIR}/periodic_L${L}_seed${SEED}.json"
