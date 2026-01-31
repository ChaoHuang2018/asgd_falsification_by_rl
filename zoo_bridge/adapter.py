# zoo_bridge/adapter.py
import os
import numpy as np
import torch
import gymnasium as gym
from gymnasium.envs.registration import register

# 复用你现有的实现（import 路径与 train.py 保持一致）
from gymnasium_env.envs.async_sgd_env import AsyncSGDEnv  # 与 train.py 相同路径
from models.cnn_cifar import SimpleCNN
from utils.data_utils import (
    load_cifar10,
    partition_cifar10_for_workers,
    get_validation_dataloader,
)

class AsyncCnnDelayV0(AsyncSGDEnv):
    """
    适配器：用你现有的数据/模型/Env 初始化流程，包装成一个可被 rl_zoo3 直接 --env 调用的 Gym 环境。
    不改动原来的 async_sgd_env.py / train.py 。
    """

    def __init__(
        self,
        # —— 环境参数（来自你的 config['env']）——
        K=10,
        max_delay=10,
        delay_budget=30,
        batch_size=128,
        target_epoch=200,              # CNN 里 episode 终止条件就是 global_epoch >= target_epoch
        reward_smooth_window=1,
        reward_type="loss",            # 与原 Env 保持一致
        window=1,
        epsilon=0.0,
        rho=0.0,
        lr=0.1,                        # 注意：这是 Env 里“全局模型”的 SGD 学习率（不是 PPO 的 lr）
        action_type="discrete",
        use_worker_loss_in_embedding=False,
        val_size=2500,
        # —— 其他常用配置 —— 
        data_dir="./data",
        seed=0,
        device: str | None = None,
        **kwargs,   # 为了向后兼容：如果你后续在 env 里新增可选键，适配器不需要改
    ):
        device = torch.device(device) if isinstance(device, str) else (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        # 1) 复用你的数据加载与划分
        train_dataset, test_dataset = load_cifar10(data_dir)  # 你的 data_utils.py
        worker_indices, val_indices = partition_cifar10_for_workers(
            train_dataset, K=K, val_size=val_size
        )
        val_loader = get_validation_dataloader(train_dataset, val_indices, batch_size=128)

        # 2) 复用你的 CNN 模型定义（与 train.py 的 lambda: SimpleCNN().to(device) 等价）
        model_class = lambda: SimpleCNN().to(device)

        # 3) 直接调用你原来的 AsyncSGDEnv 构造函数（参数名与 train.py 一致）
        super().__init__(
            model_class=model_class,
            train_dataset=train_dataset,     # 直接传训练集（你原来就是这么做的）
            worker_indices=worker_indices,
            val_indices=val_indices,
            val_loader=val_loader,
            model_type="cnn",
            seed=seed,
            device=device,
            # —— 原 env 支持的键，保持与 train.py 一致 —— 
            K=K,
            max_delay=max_delay,
            delay_budget=delay_budget,
            batch_size=batch_size,
            target_epoch=target_epoch,
            reward_smooth_window=reward_smooth_window,
            reward_type=reward_type,
            window=window,
            epsilon=epsilon,
            rho=rho,
            lr=lr,
            action_type=action_type,
            use_worker_loss_in_embedding=use_worker_loss_in_embedding,
            **kwargs,
        )

# 一旦 import 本模块就注册环境；Zoo 用 --env AsyncCnnDelay-v0 即可找到
register(
    id="AsyncCnnDelay-v0",
    entry_point="zoo_bridge.adapter:AsyncCnnDelayV0",
)
