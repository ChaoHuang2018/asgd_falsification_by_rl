#!/bin/bash
#SBATCH --job-name=async_sgd_ppo_zoo
#SBATCH --partition=quad_h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=50:00:00
#SBATCH --output=/scratch/ch5r24/slurm_logs/ppo_zoo_%A_%a.out
#SBATCH --error=/scratch/ch5r24/slurm_logs/ppo_zoo_%A_%a.err
#SBATCH --array=0          # 按行数改：如 0-2

######## 1) 环境准备 ########
PROJECT_ROOT="/home/ch5r24/Research/Asynchronous_SGD"
cd "$PROJECT_ROOT" || { echo "cd PROJECT_ROOT failed"; exit 2; }

# conda 环境
source /scratch/ch5r24/anaconda3/bin/activate delay_scheduler

# 绝对路径加入 PYTHONPATH（即使后面 pushd 也仍然可见）
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# 线程/GPU
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export CUDA_VISIBLE_DEVICES=${SLURM_JOB_GPUS:-0}

echo "[Node] Host=$(hostname)  Python=$(which python)"
python -c "import sys; print('[Node] sys.version=', sys.version); print('[Node] sys.path[0]=', sys.path[0])"

######## 2) 日志目录 ########
DATESTR=$(date +%m%d)
RANDOM_ID=$RANDOM
LOGROOT="${PROJECT_ROOT}/logs/ppo_cnn_zoo_${DATESTR}"
mkdir -p "${LOGROOT}"

LOGDIR="${LOGROOT}/exp_${SLURM_ARRAY_TASK_ID}_$(date +%H-%M-%S)_${RANDOM_ID}"
mkdir -p "${LOGDIR}"

######## 3) 读取命令（强制去 CRLF）########
# 读取第 N 行命令，并去掉可能的 \r
LINE_NUM=$((SLURM_ARRAY_TASK_ID+1))
CMD_RAW=$(sed -n "${LINE_NUM}p" PPO_list_cnn_zoo.txt | sed 's/\r$//')

if [ -z "$CMD_RAW" ]; then
  echo "Error: PPO_list_cnn_zoo.txt 第 ${LINE_NUM} 行为空或不存在。" >&2
  exit 1
fi

# 无条件附加 --gym-packages zoo_bridge.adapter（避免用户漏写）
CMD="${CMD_RAW} --gym-packages zoo_bridge.adapter"

######## 4) 在执行目录内再次“导入并注册”自检 ########
pushd "${LOGDIR}" >/dev/null

# pushd 后再补一次 PYTHONPATH（绝对路径，稳）
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

echo "[Self-check] Import + register env in LOGDIR ..."
python - <<'PY' || { echo "[Self-check] FAILED to import/register env"; exit 3; }
import os, sys, traceback
root = os.environ.get("PROJECT_ROOT", "")
if root and root not in sys.path:
    sys.path.insert(0, root)
try:
    import zoo_bridge.adapter  # 必须：adapter 内部执行 register(...)
    import gymnasium as gym
    spec = gym.envs.registration.spec("AsyncCnnDelay-v0")
    print("[Self-check] Gym spec OK:", spec.id, "->", spec.entry_point)
except Exception as e:
    print("[Self-check] ERROR:", repr(e))
    traceback.print_exc()
    raise
PY

######## 5) 执行命令 ########
echo "[Run] ${CMD}"
echo "PWD=$(pwd)" > meta.txt
echo "CMD=${CMD}" >> meta.txt
echo "PYTHONPATH=${PYTHONPATH}" >> meta.txt
echo "PY=$(which python)" >> meta.txt

# 直接执行，不追加其它 CLI 参数（避免不兼容）
eval ${CMD} > run.log 2>&1
RET=$?

popd >/dev/null

echo "Finished with code ${RET}. Outputs under: ${LOGDIR}"
exit ${RET}
