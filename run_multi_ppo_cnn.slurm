#!/bin/bash
#SBATCH --job-name=async_sgd_ppo      # 作业名字
#SBATCH --partition=swarm_a100
#SBATCH --nodes=1                 
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-task=1 
#SBATCH --mem=32G
#SBATCH --time=70:00:00
#SBATCH --output=/scratch/ch5r24/slurm_logs/ppo_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/ppo_%A_%a.err
#SBATCH --array=0              

cd /home/ch5r24/Research/Asynchronous_SGD

source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler  # 你的conda环境名

# ========== 1. 时间与顶层目录 ==========
DATESTR=$(date +%Y-%m-%d)

RANDOM_ID=$RANDOM
# 2. 日志文件夹
LOGDIR=logs/ppo_cnn_$DATESTR/exp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)_${RANDOM_ID}
mkdir -p $LOGDIR

# 启动训练
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" PPO_list_cnn.txt)
echo "Running: $CMD --logdir $LOGDIR"
eval $CMD --logdir $LOGDIR > $LOGDIR/ppo_exp_${SLURM_ARRAY_TASK_ID}.log 2>&1