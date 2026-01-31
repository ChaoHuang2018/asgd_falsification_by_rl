#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import json
import argparse
import random
from typing import Dict, Any

import numpy as np
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CheckpointCallback


# ✅ 修改这里：按你的实际路径导入
from gymnasium_env.envs.toy_asgd_1d_env import ToyASGD1DEnv, Toy1DConfig
from gymnasium_env.envs.toy_asgd_2d_env import ToyASGD2DEnv, Toy2DConfig


def make_logdir(base: str) -> str:
    os.makedirs(base, exist_ok=True)
    return base


def dump_config(path: str, cfg: Dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser("Train PPO on Toy ASGD delay scheduling envs (SB3)")

    parser.add_argument("--env", type=str, default="1d", choices=["1d", "2d"])
    # 2D 专用参数
    parser.add_argument("--lambda1", type=float, default=50.0)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--init_box", type=float, default=1.0)


    # ---- env params ----
    parser.add_argument("--feature_mode", type=str, default="norms+anchor+directional",
                        help='Observation mode: "raw" or "norms+anchor+directional" etc.')
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--D", type=int, default=10, help="max delay per worker")
    parser.add_argument("--B", type=int, default=10, help="total delay budget per step")
    parser.add_argument("--eta", type=float, default=0.2, help="learning rate for x update")
    parser.add_argument("--episode_len", type=int, default=200)
    parser.add_argument("--history_window", type=int, default=10, help="feature history stacking length")
    parser.add_argument("--normalize_obs", action="store_true", help="enable RMS normalization in env")
    parser.add_argument("--x_clip_abs", type=float, default=1e6)

    # ---- PPO params ----
    parser.add_argument("--total_timesteps", type=int, default=200_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=1.0, help="use 1.0 for undiscounted cumulative loss")
    parser.add_argument("--n_steps", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--n_epochs", type=int, default=10)

    # ---- logging / misc ----
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logdir", type=str, default="logs/toy1d_debug",
                        help="output directory for tb + checkpoints + model")
    parser.add_argument("--run_name", type=str, default="", help="tensorboard run name (optional)")
    parser.add_argument("--save_freq", type=int, default=50_000, help="checkpoint frequency in steps")
    parser.add_argument("--device", type=str, default="auto", help="cpu/cuda/auto")

    args = parser.parse_args()

    # ---- seeds ----
    # SB3 helper seeds numpy + python; we also seed torch explicitly for completeness
    set_random_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- logdir ----
    logdir = make_logdir(args.logdir)
    tb_logdir = os.path.join(logdir, "tb")
    os.makedirs(tb_logdir, exist_ok=True)

    # run name
    if args.run_name.strip():
        run_name = args.run_name.strip()
    else:
        # default informative name
        run_name = f"ppo_toy1d_{args.feature_mode}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"

    # ---- env ----
    if args.env == "1d":
        cfg = Toy1DConfig(
            # 原来的 1D 参数照旧
            K=args.K, D=args.D, B=args.B, eta=args.eta,
            episode_len=args.episode_len, history_window=args.history_window,
            feature_mode=args.feature_mode, normalize_obs=bool(args.normalize_obs),
            x_clip_abs=args.x_clip_abs,
        )
        env = ToyASGD1DEnv(cfg)
    else:
        cfg = Toy2DConfig(
            K=args.K, D=args.D, B=args.B, eta=args.eta,
            episode_len=args.episode_len, history_window=args.history_window,
            feature_mode=args.feature_mode, normalize_obs=bool(args.normalize_obs),
            x_clip_abs=args.x_clip_abs,
            lambda1=args.lambda1, lambda2=args.lambda2, init_box=args.init_box,
        )
        env = ToyASGD2DEnv(cfg)


    # ---- record config ----
    dump_config(os.path.join(logdir, "train_args.json"), vars(args))
    dump_config(os.path.join(logdir, "env_config.json"), cfg.__dict__)

    # ---- callbacks ----
    ckpt_dir = os.path.join(logdir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_cb = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=ckpt_dir,
        name_prefix="ppo"
    )

    # ---- model ----
    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=args.lr,
        gamma=args.gamma,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        ent_coef=args.ent_coef,
        clip_range=args.clip_range,
        vf_coef=args.vf_coef,
        gae_lambda=args.gae_lambda,
        n_epochs=args.n_epochs,
        tensorboard_log=tb_logdir,
        device=args.device,
    )

    # ---- train ----
    model.learn(total_timesteps=args.total_timesteps, tb_log_name=run_name, callback=checkpoint_cb)

    # ---- save final ----
    model_path = os.path.join(logdir, "model_final.zip")
    model.save(model_path)

    print(f"\n[Done] Saved final model to: {model_path}")
    print(f"[Done] TensorBoard logdir: {tb_logdir}")
    print(f"Run TensorBoard with:\n  tensorboard --logdir {tb_logdir}\n")


if __name__ == "__main__":
    main()
