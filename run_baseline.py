import yaml
import numpy as np
import torch
import sys
import os
def set_global_determinism(seed: int):
    import os, random
    import numpy as np
    import torch
    if seed is None:
        return
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

import gymnasium as gym
from gymnasium import spaces
from gymnasium_env.envs.async_sgd_env import AsyncSGDEnv
from models.cnn_cifar import SimpleCNN
from models.nano_gpt_wrapper import NanoGPTWrapper
from utils.data_utils import load_cifar10, partition_cifar10_for_workers
from utils.nano_gpt_data_utils import load_shakespeare, CharTokenizer, partition_text_for_workers
from torch.utils.tensorboard import SummaryWriter
import time
import argparse

from gymnasium_env.wrappers.action_postprocess import action_postprocess

def get_logdir(baseline_type):
    timestr = time.strftime("%Y%m%d_%H%M%S")
    logdir = f"logs/baseline/{baseline_type}_{timestr}"
    return logdir

def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='config yaml file')
    parser.add_argument('--log', default=None, help='output log file (optional)')
    parser.add_argument('--seed', type=int, default=0, help='random seed for env (optional)')
    parser.add_argument('--policy_path', type=str, default=None, help='trained RL policy path (for baseline_type=policy)')
    parser.add_argument('--logdir', type=str, default='logs/PPO_default')
    return parser.parse_args()

def main():

    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Deterministic setup
    set_global_determinism(args.seed)

    model_type = config.get('model_type', 'cnn').lower()
    K = config['env']['K']
    val_size = config['env'].get('val_size', 2500)
    batch_size = config['env'].get('batch_size', 128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # ==== 数据与划分配置 ====
    data_cfg = config.get('data', {}) if isinstance(config, dict) else {}
    partition_mode = data_cfg.get('mode', data_cfg.get('partition_mode', 'iid')).lower()
    dirichlet_alpha = float(data_cfg.get('dirichlet_alpha', 10.0))
    min_per_class = int(data_cfg.get('min_per_class', 0))
    print(f"Data partition mode: {partition_mode}, alpha={dirichlet_alpha}, min_per_class={min_per_class}")

    print("PyTorch CUDA available:", torch.cuda.is_available())
    print("Current device:", device)


    # --- 关键1：数据加载与分割 ---
    if model_type == 'cnn':
        train_dataset, test_dataset = load_cifar10("./data")
        worker_indices, val_indices = partition_cifar10_for_workers(
            train_dataset, K=K, val_size=val_size, random_state=args.seed if args.seed is not None else 42,
            mode=partition_mode, dirichlet_alpha=dirichlet_alpha, min_per_class=min_per_class)
        model_class = lambda: SimpleCNN().to(device)
        env_train_dataset = train_dataset
        print("model_class params device:", next(model_class().parameters()).device)

        # train_loader: 用全部训练数据（排除val set）
        train_indices = [idx for widx in worker_indices for idx in widx]
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(train_dataset, train_indices),
            batch_size=128, shuffle=False
        )
        # val_loader: 用val_indices
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(train_dataset, val_indices),
            batch_size=128, shuffle=False
        )
    elif model_type == 'gpt':
        text = load_shakespeare("./data")
        tokenizer = CharTokenizer(text)
        vocab_size = tokenizer.vocab_size
        block_size = config['env'].get('block_size', 64)
        worker_indices, val_indices = partition_text_for_workers(
            text, K=K, val_frac=config['env'].get('val_frac', 0.1))
        env_train_dataset = {
            'text': text,
            'tokenizer': tokenizer,
            'block_size': block_size
        }
        model_class = lambda: NanoGPTWrapper(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=config['env'].get('n_layer', 2),
            n_head=config['env'].get('n_head', 2),
            n_embd=config['env'].get('n_embd', 64),
            dropout=config['env'].get('dropout', 0.1)
        ).to(device)
        print("model_class params device:", next(model_class().parameters()).device)

        from utils.nano_gpt_data_utils import CharDataset
        # GPT train_loader: worker_indices全部flatten拼起来
        train_indices = [idx for widx in worker_indices for idx in widx]
        train_loader = torch.utils.data.DataLoader(
            CharDataset(text, train_indices, tokenizer, block_size),
            batch_size=128, shuffle=False
        )
        # GPT val_loader: 只用val_indices
        val_loader = torch.utils.data.DataLoader(
            CharDataset(text, val_indices, tokenizer, block_size),
            batch_size=128, shuffle=False
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # --- 关键2：初始化Env ---
    allowed_env_keys = [
        'K', 'max_delay', 'delay_budget', 'batch_size', 'target_epoch', 'reward_smooth_window', 'target_steps',
        'val_size', 'val_frac', 'reward_type', 'window', 'epsilon', 'rho', 'lr', 'action_type', 'use_worker_loss_in_embedding', 'feature_mode'
    ]
    env_args = {k: v for k, v in config['env'].items() if k in allowed_env_keys}
    if model_type == "gpt":
        env_args["target_steps"] = 10000

    env = AsyncSGDEnv(
        model_class=model_class,
        train_dataset=env_train_dataset,
        worker_indices=worker_indices,
        val_indices=val_indices,
        val_loader=val_loader,
        train_loader=train_loader,
        model_type=model_type,   # 
        seed=args.seed,
        device=device, 
        **env_args
    )

    baseline_type = config.get("baseline_type", "random")
    print(f"Feature mode: {config['env'].get('feature_mode', 'norms')}")
    print(f"Seed: {args.seed}")

    # 支持policy 测试
    if baseline_type == "policy":
        assert args.policy_path is not None, "You must provide --policy_path for policy testing"
        from stable_baselines3 import PPO, SAC, A2C
        algo = config.get("algorithm", "PPO").upper()
        algo_cls = {"PPO": PPO, "SAC": SAC, "A2C": A2C}[algo]
        model = algo_cls.load(args.policy_path, device=device)

    K = config["env"]["K"]
    max_delay = config["env"]["max_delay"]
    delay_budget = config["env"]["delay_budget"]
    window = config["env"].get("window", 10)
    total_timesteps = config.get("total_timesteps", 10000)

    # 在run_baseline.py开始时
    # logdir = get_logdir(baseline_type)
    # 确定日志目录
    if args.logdir:
        logdir = args.logdir
        # 确保目录存在
        os.makedirs(logdir, exist_ok=True)
    else:
        logdir = get_logdir(baseline_type)
        os.makedirs(logdir, exist_ok=True)

    print(f"Using log directory: {logdir}")
    os.makedirs(logdir if logdir is not None else 'logs', exist_ok=True)
    writer = SummaryWriter(log_dir=logdir)
    
    # 日志文件支持（可选）
    if args.log:
        sys.stdout = open(args.log, "w", buffering=1)

    print(f"Running baseline: {baseline_type}")
    episode_rewards = []
    obs, _ = env.reset()
    done = False
    step_count = 0

    # 用于最大化单worker delay等策略的参数
    target_worker = config.get("target_worker", 0)
    max_N = config.get("max_N", 2)

    # eval间隔
    if model_type == 'cnn':
        eval_interval = 100
        display_inerval = 500
    else:
        eval_interval = 50
        display_inerval = 200

    episode_reward = 0
    episode_length = 0
    episode_num = 0
    

    while step_count < total_timesteps:
        if baseline_type == "policy":
            action, _ = model.predict(obs, deterministic=True)
            action = action_postprocess(
                action, 
                max_delay=max_delay, 
                budget=delay_budget, 
                action_space=spaces.MultiDiscrete([max_delay+1]*K)
            )
        elif baseline_type == "random":
            action = np.random.randint(0, max_delay + 1, size=K)
            # 如果超budget，反复减1
            total = np.sum(action)
            while total > delay_budget:
                idxs = np.where(action > 0)[0]
                if len(idxs) == 0:
                    break  # 不会发生，但防止死循环
                i = np.random.choice(idxs)
                action[i] -= 1
                total -= 1
        elif baseline_type == "max_single":
            action = np.zeros(K, dtype=int)
            action[target_worker] = max_delay
            remaining = delay_budget - np.sum(action)
            if remaining > 0:
                base = remaining // (K - 1)
                extra = remaining % (K - 1)
                cnt = 0
                for i in range(K):
                    if i != target_worker:
                        action[i] = base
                for i in range(K):
                    if i != target_worker and cnt < extra:
                        action[i] += 1
                        cnt += 1
            else:
                action[target_worker] = min(max_delay, delay_budget)
        elif baseline_type == "max_multi":
            action = np.zeros(K, dtype=int)
            action[:max_N] = max_delay
            # 预算裁剪
            remaining = delay_budget - max_delay * max_N
            if remaining > 0:
                base = remaining // (K - max_N)
                extra = remaining % (K - max_N)
                cnt = 0
                for i in range(max_N, K):
                    action[i] = base
                for i in range(max_N, K):
                    if cnt < extra:
                        action[i] += 1
                        cnt += 1
            else:
                # 先等分给前max_N个worker
                val = delay_budget // max_N
                action[:max_N] = val
                left = delay_budget - val * max_N
                for i in range(left):
                    action[i] += 1
        elif baseline_type == "all_max":
            action = np.ones(K, dtype=int) * max_delay
            # 裁剪到budget
            total = np.sum(action)
            if total > delay_budget:
                action = (action * (delay_budget / total)).astype(int)
                # 补余数
                residue = delay_budget - np.sum(action)
                idx = np.argsort(-action)
                for i in idx[:residue]:
                    action[i] += 1
        elif baseline_type == "sync_sgd":
            action = np.zeros(K, dtype=int)
            # 此时所有delay都是0，等价于同步SGD
        elif baseline_type == "extreme":
            action = np.ones(K, dtype=int) * max_delay
            # 此时所有delay都是0，等价于同步SGD
        else:
            raise ValueError(f"Unsupported baseline_type: {baseline_type}")
        
        if step_count == 0:
            print(f"Step {step_count} action by {baseline_type}: {action}")

        if (np.sum(action)>delay_budget) or np.any(action>max_delay):
            print(f"Error: Step {step_count} action by {baseline_type}: {action}. Either exceeds budget or max delay.")
            # 终止程序，返回状态码 1
            sys.exit(1)

        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        episode_reward += reward
        episode_length += 1

        if step_count == 1 or step_count % eval_interval == 0 or done:
            train_loss = env.eval_training_loss()
            val_acc = env.eval_val_accuracy()
            val_loss = env.eval_val_loss()
            writer.add_scalar("eval/train_loss", train_loss, step_count)
            writer.add_scalar("eval/val_accuracy", val_acc, step_count)
            writer.add_scalar("eval/val_loss", val_loss, step_count)

        step_loss = info.get("server_loss", None)
        if step_loss is not None:
            writer.add_scalar("server_loss/step", step_loss, step_count)

        # 输出关键信息
        if step_count == 1 or step_count % display_inerval == 0 or done:
            print(f"Step {step_count}: "
                  f"Reward={reward:.4f}, "
                  f"ServerLoss={info.get('server_loss', 'N/A'):.4f}, "
                  f"TrainLoss={train_loss:.4f}, "
                  f"ValuateAccuracy={val_acc:.4f}, "
                  f"ValuateLoss={val_loss:.4f}, "
                  f"Epoch={info.get('epoch', 'N/A')}, "
                  f"ParamNorm={info.get('param_norm', 'N/A'):.2f}, "
                #   f"MeanGradNorm={info.get('mean_grad_norm', 'N/A'):.2f}, "
                  f"MeanWorkerLoss={info.get('mean_worker_loss', 'N/A'):.4f}")
            sys.stdout.flush()

        if terminated or truncated or (model_type == 'cnn' and step_count == 7200):
            # 用于比较而不是训练，所以只看一个episode
            writer.add_scalar("rollout/ep_rew_mean", episode_reward, step_count)
            print(f"Episode done: RewardSum={episode_reward:.2f} Len={episode_length}")
            break
            # print(f"Episode {episode_num}: RewardSum={episode_reward:.2f} Len={episode_length}")
            # episode_reward = 0
            # episode_length = 0
            # episode_num += 1
            # obs = env.reset()

    writer.close()
    print("Baseline experiment finished.")

if __name__ == "__main__":
    main()
