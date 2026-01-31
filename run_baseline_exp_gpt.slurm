#!/bin/bash
#SBATCH --job-name=sgd_multi_exp
#SBATCH --partition=swarm_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --array=1-5  # 7个实验，编号2~6
#SBATCH --output=/scratch/ch5r24/slurm_logs/exp_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/exp_%A_%a.err

cd /home/ch5r24/Research/Asynchronous_SGD

source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

# 1. 生成今天的日期字符串
DATESTR=$(date +%Y-%m-%d)

# 2. 日志文件夹
LOGDIR=logs/baseline_gpt_$DATESTR/exp_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)
mkdir -p $LOGDIR

# 3. 运行实验并把输出重定向到以日期命名的目录下
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" baseline_list_gpt.txt)
echo "Running: $CMD --logdir $LOGDIR"
eval $CMD --logdir $LOGDIR > $LOGDIR/exp_${SLURM_ARRAY_TASK_ID}.log 2>&1
