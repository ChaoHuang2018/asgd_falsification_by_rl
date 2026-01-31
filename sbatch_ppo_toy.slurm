#!/bin/bash
#SBATCH --job-name=toy_ppo
#SBATCH --partition=swarm_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=0                 # toy 1D 不需要 GPU
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/ch5r24/slurm_logs/toy1d_ppo_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/toy1d_ppo_%A_%a.err
#SBATCH --array=0-9                       # 10 tasks = 2 configs * 5 seeds

cd /home/ch5r24/Research/Asynchronous_SGD || exit 1
source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

# ========== 1. 时间与顶层目录 ==========
DATESTR=$(date +%Y-%m-%d)
RANDOM_ID=$RANDOM
TOY_EXP="2d"   # "1d" or "2d"

TOY2D_PARA=""
ETA="0.2"

if [ "$TOY_EXP" == "2d" ]; then
  TOY2D_PARA="--lambda1 50 --lambda2 1 --init_box 1.0"
  ETA="0.02"   # 2D 下强烈建议先用小一点的 eta 跑通并观察
fi

# ========== 2. 日志文件夹 ==========
LOGROOT=logs/ppo_toy${TOY_EXP}_${DATESTR}
LOGDIR=${LOGROOT}/exp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)_${RANDOM_ID}
mkdir -p "$LOGDIR"

# ========== 3. 映射 array_id -> (feature_mode, seed) ==========
SEED=$((SLURM_ARRAY_TASK_ID % 5))

if [ $SLURM_ARRAY_TASK_ID -lt 5 ]; then
  FEATURE_MODE="raw"
  NORM_FLAG=""
else
  FEATURE_MODE="norms+anchor+directional"
  NORM_FLAG="--normalize_obs"
fi

RUN_NAME="toy${TOY_EXP}_${FEATURE_MODE}_seed${SEED}"

echo "=============================="
echo "Toy${TOY_EXP} PPO run"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Feature mode: ${FEATURE_MODE}"
echo "Seed: ${SEED}"
echo "Logdir: ${LOGDIR}"
echo "Run name: ${RUN_NAME}"
echo "ETA: ${ETA}"
echo "2D_PARA: ${TOY2D_PARA}"
echo "=============================="

# ========== 4. 启动训练 ==========
CMD="python -m toy_examples.train_toy \
  --env ${TOY_EXP} \
  ${TOY2D_PARA} \
  --feature_mode ${FEATURE_MODE} \
  --seed ${SEED} \
  --logdir ${LOGDIR} \
  --run_name ${RUN_NAME} \
  ${NORM_FLAG} \
  --K 3 --D 10 --B 10 \
  --eta ${ETA} \
  --episode_len 200 \
  --history_window 10 \
  --total_timesteps 200000 \
  --gamma 0.98 \
  --n_steps 1024 --batch_size 256 \
  --lr 3e-4 \
  --save_freq 50000 \
  --device cpu"

echo "Running: $CMD"
eval $CMD > "${LOGDIR}/train.log" 2>&1

echo "Done. TensorBoard logs are in: ${LOGDIR}/tb"
