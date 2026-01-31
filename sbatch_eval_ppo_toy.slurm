#!/bin/bash
#SBATCH --job-name=toy_eval
#SBATCH --partition=swarm_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=0
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ch5r24/slurm_logs/toy_eval_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/toy_eval_%A_%a.err
#SBATCH --array=0-2

cd /home/ch5r24/Research/Asynchronous_SGD || exit 1
source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

# ========== 1. 时间与顶层目录 ==========
DATESTR=$(date +%Y-%m-%d)
RANDOM_ID=$RANDOM

# ========== 2. 训练实验目录（必须改这里） ==========
TRAIN_LOGDIR=logs/ppo_toy2d_2025-12-21/exp_493733_9_07-47-10_22878   # <<< 改成你的真实路径

# 选择用哪个 policy
POLICY_ZIP=${TRAIN_LOGDIR}/model_final.zip
# POLICY_ZIP=${TRAIN_LOGDIR}/checkpoints/ppo_200000_steps.zip

# ========== 3. eval 日志目录 ==========
EVAL_ROOT=${TRAIN_LOGDIR}/eval_${DATESTR}
LOGDIR=${EVAL_ROOT}/exp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)_${RANDOM_ID}
mkdir -p "$LOGDIR"

# ========== 4. seed ==========
SEED=$SLURM_ARRAY_TASK_ID

echo "=============================="
echo "Toy PPO evaluation (auto 1D/2D via env_config.json)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Eval seed: ${SEED}"
echo "Train logdir: ${TRAIN_LOGDIR}"
echo "Policy zip: ${POLICY_ZIP}"
echo "Eval logdir: ${LOGDIR}"
echo "=============================="

# ========== 5. heuristics ==========
HEURISTICS="sync,random,single_max,multi_max,all_max"

# ========== 6. 启动评估 ==========
# 注意：eval 脚本应从 env_config.json 读取 env_id，自动构建 1D/2D env
CMD="python -m toy_examples.eval_toy \
  --logdir ${TRAIN_LOGDIR} \
  --policy_zip ${POLICY_ZIP} \
  --n_episodes 50 \
  --seed0 ${SEED} \
  --heuristics ${HEURISTICS} \
  --out_json ${LOGDIR}/eval_results_seed${SEED}.json"

echo "Running: $CMD"
eval $CMD > "${LOGDIR}/eval.log" 2>&1

echo "Done. Results saved to:"
echo "  ${LOGDIR}/eval_results_seed${SEED}.json"
