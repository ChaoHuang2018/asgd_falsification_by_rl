import yaml
import numpy as np
import torch
import random
import gymnasium as gym
from stable_baselines3 import PPO, SAC, A2C
from gymnasium_env.envs.async_sgd_env import AsyncSGDEnv
from models.cnn_cifar import SimpleCNN
from models.nano_gpt_wrapper import NanoGPTWrapper
from utils.data_utils import load_cifar10, partition_cifar10_for_workers
from utils.nano_gpt_data_utils import load_shakespeare, CharTokenizer, partition_text_for_workers
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from torch.utils.tensorboard import SummaryWriter
import argparse
import time
import math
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


def save_checkpoint(model, episode_id, logdir='checkpoints'):
    import os
    os.makedirs(logdir, exist_ok=True)
    # 保存当前episode_id
    with open(os.path.join(logdir, "current_episode.txt"), "w") as f:
        f.write(str(episode_id))
    # 保存policy模型（以最新为准）
    model.save(os.path.join(logdir, f"policy_episode{episode_id}.zip"))
    # tensorboard日志自动append，无需特殊处理

def load_checkpoint(model_class, logdir, device):
    import os
    # 加载当前episode_id
    episode_path = os.path.join(logdir, "current_episode.txt")
    if os.path.exists(episode_path):
        with open(episode_path, "r") as f:
            episode_id = int(f.read())
    else:
        episode_id = 0
    # 加载最新policy（如有）
    policy_path = os.path.join(logdir, f"policy_episode{episode_id}.zip")
    if os.path.exists(policy_path):
        from stable_baselines3 import PPO, SAC, A2C 
        model = model_class.load(policy_path, device=device)
        print(f"恢复policy: {policy_path}")
    else:
        model = None  # 需在主流程初始化新policy
    return model, episode_id

def get_steps_per_episode_and_total_episodes(workers_subsets, batch_size, epochs_per_episode, total_timesteps):
    # 每个worker本地epoch需要的步数
    per_worker_epoch_steps = [math.ceil(len(indices) / batch_size) for indices in workers_subsets]
    steps_per_epoch = max(per_worker_epoch_steps)
    steps_per_episode = steps_per_epoch * epochs_per_episode
    total_episodes = total_timesteps // steps_per_episode
    return steps_per_episode, total_episodes

def get_logdir(algo_name):
    timestr = time.strftime("%Y%m%d_%H%M%S")
    logdir = f"logs/{algo_name}/{algo_name}_{timestr}"
    return logdir

# 打印训练中间信息
class PrintInfoCallback(BaseCallback):
    def __init__(self, print_freq=1000, mean_window=10, verbose=1):
        super().__init__(verbose)
        self.print_freq = print_freq
        self.mean_window = mean_window
        self.episode_rewards = []  # 存储每个episode的reward总和
        self.action_window = []

    def _on_step(self) -> bool:
        # SB3的env会把done=true时的episode reward放在info['episode']['r']
        infos = self.locals.get("infos", None)
        if infos:
            for info in infos:
                ep_info = info.get('episode')
                if ep_info and 'r' in ep_info:
                    self.episode_rewards.append(ep_info['r'])
         # 记录action，用于考察分布variance
        action = self.locals.get("actions", None)
        if action is not None:
            if isinstance(action, np.ndarray):
                for act in action:
                    self.action_window.append(act.copy())
            else:
                self.action_window.append(np.array(action).copy())
        if self.n_calls == 1:
            print("Training started and callback is active!")
            sys.stdout.flush()
        if self.n_calls == 1 or self.n_calls % self.print_freq == 0:
            info = infos[-1] if infos and len(infos) > 0 else {}
            mean_ep_rew = np.mean(self.episode_rewards[-self.mean_window:]) if self.episode_rewards else float('nan')
            print(f"Step {self.n_calls}: "
                  f"Reward={info.get('reward', 'N/A'):.4f}, "
                  f"ServerLoss={info.get('server_loss', 'N/A'):.4f}, "
                  f"Epoch={info.get('epoch', 'N/A')}, "
                  f"ParamNorm={info.get('param_norm', 'N/A'):.2f}, "
                #   f"MeanGradNorm={info.get('mean_grad_norm', 'N/A'):.2f}, "
                  f"MeanWorkerLoss={info.get('mean_worker_loss', 'N/A'):.4f}, "
                  f"MeanEpisodeReward(last{self.mean_window})={mean_ep_rew:.3f}")
            if self.action_window:
                actions_arr = np.stack(self.action_window)  # (window, K)
                # 计算每步delay的方差，取平均
                variances = np.var(actions_arr, axis=1)  # shape: (window,)
                mean_var = np.mean(variances)
                print(f"Step {self.n_calls}: Average action variance (per step, last {len(self.action_window)}): {mean_var:.4f}")
            sys.stdout.flush()
            self.action_window.clear()
        return True

# 记录最后一个episode reward/loss用于和baseline比较
class SaveFinalEpisodeRewardsCallback(BaseCallback):
    def __init__(self, steps_per_episode, total_episodes, logdir="logs", verbose=0):
        super().__init__(verbose)
        self.steps_per_episode = steps_per_episode
        self.total_episodes = total_episodes
        os.makedirs(logdir if logdir is not None else 'logs', exist_ok=True)
        self.writer = SummaryWriter(log_dir=logdir)
        self.episode_rewards = []
        self.episode_num = 0
        self.in_final_episode = False
        self.step_in_episode = 0

    def _on_step(self) -> bool:
        reward = self.locals["rewards"][0] if isinstance(self.locals["rewards"], (list, np.ndarray)) else self.locals["rewards"]
        # 是否新episode（环境reset了）
        dones = self.locals["dones"]
        if self.in_final_episode:
            self.writer.add_scalar("final_episode/server_loss", reward, self.step_in_episode)
            self.episode_rewards.append(reward)
            self.step_in_episode += 1

        # 检查episode切换
        if dones[0]:  # 只考虑第一个环境（非vectorized）
            self.episode_num += 1
            self.step_in_episode = 0
            if self.episode_num == self.total_episodes:
                self.in_final_episode = True
                self.episode_rewards = []
            else:
                self.in_final_episode = False
                self.episode_rewards = []
        return True

    def _on_training_end(self) -> None:
        if self.in_final_episode and self.episode_rewards:
            # 保存npy到本地
            np.save("final_episode_loss.npy", np.array(self.episode_rewards))
        self.writer.close()


class SaveOnEpisodeEndCallback(BaseCallback):
    def __init__(self, save_freq=1, logdir="checkpoints", verbose=0):
        super().__init__(verbose)
        self.episode_id = 0
        self.save_freq = save_freq
        self.logdir = logdir

    def _on_step(self) -> bool:
        dones = self.locals["dones"]
        if any(dones):  # 只要有done就保存
            self.episode_id += 1
            if self.episode_id % self.save_freq == 0:
                self.model.save(f"{self.logdir}/policy_episode{self.episode_id}.zip")
        return True

def calc_action_variance_baselines(K, max_delay, delay_budget, max_multiple_N=2, num_random=10000, seed=42):
    # max_single
    mean = delay_budget / K
    if delay_budget >= max_delay:
        max_single_action = np.zeros(K)
        max_single_action[0] = min(max_delay, delay_budget)
        remain = delay_budget - max_delay
        # 多余的budget随机分给剩余worker（clip到max_delay）
        for i in range(1, K):
            if remain <= 0:
                break
            add = min(remain, max_delay)
            max_single_action[i] = add
            remain -= add
    else:
        # delay_budget < max_delay, 只给一个worker
        max_single_action = np.zeros(K)
        max_single_action[0] = delay_budget

    max_single_var = np.var(max_single_action)

    # max_multiple: 前N个worker分配max_delay
    N = min(max_multiple_N, K, delay_budget // max_delay)
    max_multiple_action = np.zeros(K)
    if N > 0:
        for i in range(N):
            max_multiple_action[i] = max_delay
        remain = delay_budget - N * max_delay
        for i in range(N, K):
            if remain <= 0:
                break
            add = min(remain, max_delay)
            max_multiple_action[i] = add
            remain -= add
    max_multiple_var = np.var(max_multiple_action)

    # all_max: 尽量让所有worker都一样，且不超delay_budget
    avg = delay_budget // K
    residue = delay_budget - avg * K
    all_max_action = np.ones(K) * avg
    for i in range(residue):
        all_max_action[i] += 1
    all_max_var = np.var(all_max_action)

    # random baseline (采样num_random次平均方差)
    rng = np.random.default_rng(seed)
    random_vars = []
    for _ in range(num_random):
        action = rng.integers(0, max_delay + 1, size=K)
        while action.sum() > delay_budget:
            idxs = np.where(action > 0)[0]
            if len(idxs) == 0:
                break
            i = rng.choice(idxs)
            action[i] -= 1
        random_vars.append(np.var(action))
    random_var_mean = np.mean(random_vars)
    random_var_std = np.std(random_vars)

    return {
        "max_single_var": max_single_var,
        "max_multiple_var": max_multiple_var,
        "all_max_var": all_max_var,
        "random_var_mean": random_var_mean,
        "random_var_std": random_var_std,
        "params": dict(K=K, max_delay=max_delay, delay_budget=delay_budget, max_multiple_N=max_multiple_N)
    }

def print_exp_config(config):
    print("========== 当前实验主配置 ==========")
    print(f"Data partition mode: {config['data'].get('partition_mode')}, alpha={config['data'].get('dirichlet_alpha')}, min_per_class={config['data'].get('min_per_class')}")
    print(f"total_timesteps: {config.get('total_timesteps')}")
    print(f"target_steps:    {config['env'].get('target_steps')}")
    print(f"policy_kwargs:   {config.get('policy_kwargs')}")
    print(f"feature_mode:   {config['env'].get('feature_mode')}")
    print("PPO参数：")
    print(f"  n_steps:       {config.get('n_steps')}")
    print(f"  gae_lambda:    {config.get('gae_lambda')}")
    print(f"  clip_range:    {config.get('clip_range')}")
    print(f"  ent_coef:      {config.get('ent_coef')}")
    print(f"  learning_rate: {config.get('learning_rate')}")
    print("===================================")

def save_config(config, logdir):
    os.makedirs(logdir, exist_ok=True)
    config_path = os.path.join(logdir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"[INFO] 配置已保存到 {config_path}")

def safe_tag(x, prefix):
    """Convert float to safe short tag like l3e4, e2e3"""
    if x is None:
        return f"{prefix}NA"
    x = float(x)
    exp = f"{x:.0e}"   # e.g. '3e-04'
    # 手动解析科学计数法
    base, _, exp_part = exp.partition("e")
    exp_int = int(exp_part)   # -04 -> -4
    return f"{prefix}{base}e{abs(exp_int)}"

def make_logdir(config, seed, base_logdir):
    special_keys = {"n_steps","gae_lambda","clip_range","ent_coef","buffer_size","tau","train_freq","gradient_steps","learning_rate"}
    special_kwargs = {k: v for k, v in config.items() if k in special_keys}

    lr  = safe_tag(special_kwargs.get("learning_rate"), "l")   # l3e4
    ent = safe_tag(special_kwargs.get("ent_coef"), "e")        # e2e3
    nst = special_kwargs.get("n_steps")

    # 你原本的命名规则
    # name = f"{model_type}_lr{lr}_ent{ent}_n{nst}_seed{seed}"
    name = f"{lr}_{ent}_s{seed}"
    # 拼在 base_logdir 下
    return os.path.join(base_logdir, name)

# 支持命令行指定yaml和seed
parser = argparse.ArgumentParser()
parser.add_argument("config", nargs="?", default="configs/ppo_async.yaml", help="配置文件")
parser.add_argument("--seed", type=int, default=None, help="随机种子（可选）")
parser.add_argument("--logdir", type=str, default=None)
# parser.add_argument("--base_logdir", type=str, default="logs")  # 可由 Slurm 传入
# parser.add_argument("--resolve_logdir_only", action="store_true")
args = parser.parse_args()

config_file = args.config
seed = args.seed

with open(config_file, "r") as f:
    config = yaml.safe_load(f)

logdir = args.logdir

# if args.resolve_logdir_only:
#     # 决定 logdir
#     logdir = make_logdir(
#         config=config,
#         seed=args.seed,
#         base_logdir=args.base_logdir
#     )
#     print(logdir, end="", flush=True)
#     sys.exit(0)
# else:
#     logdir = args.logdir

# # ……真正训练前创建目录并把路径写入
# os.makedirs(logdir, exist_ok=True)

print_exp_config(config)
# print(f"Data partition mode: {partition_mode}, alpha={dirichlet_alpha}, min_per_class={min_per_class}")
# 设置全局随机种子（如果指定）
set_global_determinism(seed)


# 数据加载和分割
model_type = config.get('model_type', 'cnn').lower()
K = config['env']['K']
max_delay = config['env']['max_delay']
delay_budget = config['env']['delay_budget']
max_multiple_N = config['env'].get('max_N', 2)
val_size = config['env'].get('val_size', 2500)
batch_size = config['env'].get('batch_size', 128)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ==== 数据与划分配置 ====
data_cfg = config.get('data', {}) if isinstance(config, dict) else {}
partition_mode = data_cfg.get('mode', data_cfg.get('partition_mode', 'iid')).lower()
dirichlet_alpha = float(data_cfg.get('dirichlet_alpha', 10.0))
min_per_class = int(data_cfg.get('min_per_class', 0))


# cnn或gpt
if model_type == 'cnn':
    train_dataset, test_dataset = load_cifar10("./data")
    worker_indices, val_indices = partition_cifar10_for_workers(
        train_dataset, K=K, val_size=val_size, random_state=seed if seed is not None else 42,
        mode=partition_mode, dirichlet_alpha=dirichlet_alpha, min_per_class=min_per_class)
    model_class = lambda: SimpleCNN().to(device)
    env_train_dataset = train_dataset  # 传给env的参数
    
    # === 初始化val_loader ===
    from torch.utils.data import DataLoader, Subset
    val_loader = DataLoader(
        Subset(train_dataset, val_indices),
        batch_size=128, shuffle=False, drop_last=False
    )
    # train_loader = DataLoader(env_train_dataset, batch_size=128, shuffle=False, drop_last=False)
elif model_type == 'gpt':
    # Shakespeare数据，tokenizer，文本分割
    text = load_shakespeare("./data")
    tokenizer = CharTokenizer(text)
    vocab_size = tokenizer.vocab_size
    block_size = config['env'].get('block_size', 64)
    # 乱序
    worker_indices, val_indices = partition_text_for_workers(
        text, K=K, val_frac=config['env'].get('val_frac', 0.1), ifshuffle=False)
    # 用dict方式传给env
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

    from torch.utils.data import DataLoader
    from utils.nano_gpt_data_utils import CharDataset
    val_loader = DataLoader(
        CharDataset(text, val_indices, tokenizer, block_size),
        batch_size=128, shuffle=False, drop_last=False
    )
    # train_loader = DataLoader(CharDataset(text, train_indices, tokenizer, block_size), batch_size=128, shuffle=False, drop_last=False)
else:
    raise ValueError(f"Unknown model_type: {model_type}")


allowed_env_keys = [
    'K', 'max_delay', 'delay_budget', 'batch_size', 'target_epoch', 'reward_smooth_window', 'target_steps',
    'val_size', 'val_frac', 'reward_type', 'window', 'epsilon', 'rho', 'lr', 'action_type', 'use_worker_loss_in_embedding', 'feature_mode', 'beta'
]
env_args = {k: v for k, v in config['env'].items() if k in allowed_env_keys}

# 初始化Env
env = AsyncSGDEnv(
    model_class=model_class,
    train_dataset=env_train_dataset,
    worker_indices=worker_indices,
    val_indices=val_indices,
    val_loader=val_loader,
    model_type=model_type,   # 
    seed=seed,
    device=device, 
    **env_args
)

# 按算法选择类和专属参数
algo_name = config['algorithm'].upper()
algo_map = {
    "PPO": PPO,
    "SAC": SAC,
    "A2C": A2C,
}
RLAlgo = algo_map.get(algo_name)
if RLAlgo is None:
    raise ValueError(f"Unsupported RL algorithm: {algo_name}")

# 通用与专属参数分开处理
common_kwargs = {
    "policy": "MlpPolicy",
    "env": env,
    "verbose": 1,
    "policy_kwargs": config.get("policy_kwargs", {}),
    "tensorboard_log": args.logdir
}
# RL算法专属参数
special_keys = {"n_steps", "gae_lambda", "clip_range", "ent_coef", "gamma", "vf_coef", "max_grad_norm", "use_sde", "learning_rate", "n_epochs", "batch_size"}
special_kwargs = {k: v for k, v in config.items() if k in special_keys}
# 有的算法用到env以外参数，比如SAC/PPO的learning_rate，如果没写则用默认

# 打印方差信息，用于判断policy倾向于哪种启发式策略
res = calc_action_variance_baselines(K, max_delay, delay_budget, max_multiple_N)
print("Baseline Variance (for reference):")
print(f"max_single:   {res['max_single_var']:.4f}")
print(f"max_multiple: {res['max_multiple_var']:.4f}")
print(f"all_max:      {res['all_max_var']:.4f}")
print(f"random:       {res['random_var_mean']:.4f} ± {res['random_var_std']:.4f}")
sys.stdout.flush()

# 在run_baseline.py开始时
# logdir = get_logdir(algo_name)
# logdir = args.logdir






os.makedirs(logdir if logdir is not None else 'logs', exist_ok=True)
writer = SummaryWriter(log_dir=logdir)
save_config(config, logdir)

# 获取每个episode数和每个episode的步数
if model_type == 'cnn':
    steps_per_episode, total_episodes = get_steps_per_episode_and_total_episodes(
        workers_subsets=worker_indices, batch_size=config['env']['batch_size'], epochs_per_episode=config['env']['target_epoch'], total_timesteps=config['total_timesteps']
    )
else:
    steps_per_episode = config['env'].get('target_steps', 5000)
    total_episodes = config.get('total_timesteps', 200000) // steps_per_episode



callback = CallbackList([
    PrintInfoCallback(print_freq=500),
    # SaveFinalEpisodeRewardsCallback(
    #     steps_per_episode=steps_per_episode,
    #     total_episodes=total_episodes,
    #     logdir=logdir
    # ),
    SaveOnEpisodeEndCallback(
        save_freq=10, 
        logdir=logdir+"/checkpoints"
    ),
])

# ==== 断点恢复 ====
model, start_episode = load_checkpoint(RLAlgo, logdir=logdir, device=device)
if model is None:
    model = RLAlgo(**common_kwargs, **special_kwargs, device=device)
    start_episode = 0
    print(f"新建RL模型，从episode 0开始训练")
else:
    print(f"断点恢复，从episode {start_episode}继续训练")



print("PyTorch CUDA available:", torch.cuda.is_available())
print("Current device:", device)
print("model_class params device:", next(model_class().parameters()).device)

save_freq = 20
episode_id = start_episode
print(f"steps_per_episode={steps_per_episode}, total_episodes={total_episodes}")
model.learn(
            total_timesteps=config['total_timesteps'],
            reset_num_timesteps=False,
            callback=callback  # 仍然可以用你的callback，tensorboard也不断
        )
# # ==== 训练主循环 ====
# while episode_id < total_episodes:
#     done = False
#     while not done:
#         print(f"=== Episode {episode_id+1}/{total_episodes} ===")
#         # 每次reset会自动用seed+episode_id初始化环境，保证复现性
#         obs, info = env.reset(seed=seed)   # env内reset用全局seed+episode_id设定所有随机数
#         # SB3每次learn走steps_per_episode步
#         model.learn(
#             total_timesteps=steps_per_episode,
#             reset_num_timesteps=False,
#             callback=callback  # 仍然可以用你的callback，tensorboard也不断
#         )
#         if (episode_id+1)%save_freq == 0:
#             save_checkpoint(model, episode_id+1, logdir=logdir)
#             print(f"Checkpoint已保存至 {logdir}, 当前episode: {episode_id+1}")

print("全部训练完成，最终模型保存至", logdir)
model.save(f"{logdir}/{algo_name.lower()}_{model_type}_asyncsgd_policy")

