#!/bin/bash
#SBATCH --job-name=sgd_multi_exp
#SBATCH --partition=swarm_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --array=0 # 9个实验，编号0~8
#SBATCH --output=/scratch/ch5r24/slurm_logs/exp_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/exp_%A_%a.err

cd /home/ch5r24/Research/Asynchronous_SGD

source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

# 1. 生成今天的日期字符串
DATESTR=$(date +%Y-%m-%d)

# 生成唯一的时间戳（包含微秒确保唯一性）
TIMESTAMP=$(date +%Y%m%d_%H%M%S_%N | cut -c1-21)  # 精确到微秒前3位


# 2. 日志文件夹
LOGDIR=logs/baseline_cnn_PPO_$DATESTR/exp_${SLURM_ARRAY_TASK_ID}_${TIMESTAMP}
mkdir -p $LOGDIR

# 3. 运行实验并把输出重定向到以日期命名的目录下
CMD=$(grep -v '^\s*#' baseline_PPO_cnn.txt | sed -n "$((SLURM_ARRAY_TASK_ID+1))p")
echo "Running: $CMD --logdir $LOGDIR"
# eval $CMD --logdir $LOGDIR > $LOGDIR/exp_${SLURM_ARRAY_TASK_ID}.log 2>&1
eval $CMD --logdir $LOGDIR 2>&1 | tee $LOGDIR/exp_${SLURM_ARRAY_TASK_ID}.log