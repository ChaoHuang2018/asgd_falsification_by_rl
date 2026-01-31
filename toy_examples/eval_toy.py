#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Dict, Tuple, List, Optional, Callable, Any

import numpy as np

# SB3 is only needed if you evaluate a saved policy
try:
    from stable_baselines3 import PPO
except Exception:
    PPO = None

from gymnasium_env.envs.toy_asgd_1d_env import ToyASGD1DEnv, Toy1DConfig
from gymnasium_env.envs.toy_asgd_2d_env import ToyASGD2DEnv, Toy2DConfig

DelayVec = Tuple[int, ...]


def load_env_from_logdir(logdir: str):
    path = os.path.join(logdir, "env_config.json")
    with open(path, "r") as f:
        d = json.load(f)

    env_id = d.get("env_id", "toy1d")  # 兼容旧 1D（没有 env_id 的老日志）
    if env_id == "toy2d":
        cfg = Toy2DConfig(**d)
        env = ToyASGD2DEnv(cfg)
    else:
        cfg = Toy1DConfig(**d)
        env = ToyASGD1DEnv(cfg)
    return env, cfg


def build_action_index(env: Any) -> Dict[DelayVec, int]:
    # env.actions is list of legal delay vectors
    idx: Dict[DelayVec, int] = {}
    for i, d in enumerate(env.actions):
        idx[tuple(d)] = i
    return idx


# -----------------------
# Heuristic policies (produce DelayVec)
# -----------------------

def h_sync(K: int, D: int, B: int, rng: np.random.Generator) -> DelayVec:
    return tuple([0] * K)


def h_all_max_equal(K: int, D: int, B: int, rng: np.random.Generator) -> DelayVec:
    # Maximize delays subject to sum<=B and each<=D, distribute as evenly as possible.
    base = min(D, B // K)
    rem = B - base * K
    d = [base] * K
    i = 0
    while rem > 0 and i < K:
        if d[i] < D:
            d[i] += 1
            rem -= 1
        i += 1
    return tuple(d)


def h_random_legal(env: Any, rng: np.random.Generator) -> DelayVec:
    # Uniform over enumerated legal delay vectors
    j = int(rng.integers(low=0, high=len(env.actions)))
    return tuple(env.actions[j])


def _random_partition(total: int, n: int, rng: np.random.Generator) -> List[int]:
    # Uniform-ish random nonnegative partition of 'total' into n buckets
    if n <= 0:
        return []
    cuts = sorted(rng.integers(low=0, high=total + 1, size=n - 1).tolist())
    parts = []
    prev = 0
    for c in cuts:
        parts.append(int(c - prev))
        prev = c
    parts.append(int(total - prev))
    return parts


def h_single_max(K: int, D: int, B: int, rng: np.random.Generator) -> DelayVec:
    # Pick one victim worker, set delay=D, distribute remaining budget randomly
    if B < D:
        return h_all_max_equal(K, D, B, rng)

    victim = int(rng.integers(0, K))
    rem = B - D
    parts = _random_partition(rem, K - 1, rng)
    parts = [min(D, p) for p in parts]

    d = [0] * K
    d[victim] = D
    j = 0
    for i in range(K):
        if i == victim:
            continue
        d[i] = parts[j]
        j += 1

    # enforce sum<=B
    s = sum(d)
    if s > B:
        overflow = s - B
        for i in range(K):
            if i == victim:
                continue
            take = min(d[i], overflow)
            d[i] -= take
            overflow -= take
            if overflow <= 0:
                break

    return tuple(d)


def h_multi_max(K: int, D: int, B: int, rng: np.random.Generator) -> DelayVec:
    # Pick two victim workers, set delay=D, distribute remaining budget randomly
    if K < 2:
        return h_single_max(K, D, B, rng)

    if B < 2 * D:
        return h_single_max(K, D, B, rng)

    victims = rng.choice(K, size=2, replace=False).tolist()
    rem = B - 2 * D
    parts = _random_partition(rem, K - 2, rng)
    parts = [min(D, p) for p in parts]

    d = [0] * K
    d[int(victims[0])] = D
    d[int(victims[1])] = D
    j = 0
    for i in range(K):
        if i in victims:
            continue
        d[i] = parts[j]
        j += 1

    # enforce sum<=B
    s = sum(d)
    if s > B:
        overflow = s - B
        for i in range(K):
            if i in victims:
                continue
            take = min(d[i], overflow)
            d[i] -= take
            overflow -= take
            if overflow <= 0:
                break

    return tuple(d)


# -----------------------
# Rollout evaluator
# -----------------------

def rollout_episode(env: Any,
                    action_idx: Dict[DelayVec, int],
                    policy: Optional[object],
                    heuristic: Optional[Callable],
                    rng: np.random.Generator,
                    seed: int) -> float:
    obs, _ = env.reset(seed=seed)
    done = False
    total_r = 0.0

    while not done:
        if policy is not None:
            a, _ = policy.predict(obs, deterministic=True)
            a = int(a)
        else:
            if heuristic.__name__ == "h_random_legal":
                d = h_random_legal(env, rng)
            else:
                d = heuristic(env.K, env.D, env.B, rng)
            a = action_idx[d]

        obs, r, term, trunc, _ = env.step(a)
        total_r += float(r)
        done = bool(term or trunc)

    return total_r


def summarize(xs: List[float]) -> Dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(arr.max()),
    }


def main():
    parser = argparse.ArgumentParser("Evaluate Toy (1D/2D auto) RL policy vs heuristics")
    parser.add_argument("--logdir", type=str, required=True,
                        help="Training logdir containing env_config.json")
    parser.add_argument("--policy_zip", type=str, default="",
                        help="Path to SB3 PPO .zip file (model_final.zip or checkpoint). If empty, skip RL.")
    parser.add_argument("--n_episodes", type=int, default=50)
    parser.add_argument("--seed0", type=int, default=0)
    parser.add_argument("--out_json", type=str, default="",
                        help="Optional output json path for results")
    parser.add_argument("--heuristics", type=str, default="sync,random,single_max,multi_max,all_max",
                        help="Comma-separated list: sync,random,single_max,multi_max,all_max")
    args = parser.parse_args()

    env, cfg = load_env_from_logdir(args.logdir)
    action_idx = build_action_index(env)

    print(f"[Info] Loaded env_id={getattr(cfg, 'env_id', 'toy1d')} "
          f"K={env.K} D={env.D} B={env.B} eta={cfg.eta} episode_len={cfg.episode_len}")

    rng = np.random.default_rng(args.seed0 + 12345)

    # Load policy if provided
    policy = None
    if args.policy_zip:
        if PPO is None:
            raise RuntimeError("stable-baselines3 not installed, cannot load policy.")
        policy = PPO.load(args.policy_zip)

    # Build heuristic map
    hmap = {
        "sync": h_sync,
        "random": h_random_legal,  # special (needs env)
        "single_max": h_single_max,
        "multi_max": h_multi_max,
        "all_max": h_all_max_equal,
    }
    names = [x.strip() for x in args.heuristics.split(",") if x.strip()]
    for n in names:
        if n not in hmap:
            raise ValueError(f"Unknown heuristic: {n}. Choose from {list(hmap.keys())}")

    results: Dict[str, Dict[str, object]] = {}

    # Evaluate RL policy
    if policy is not None:
        xs = []
        for i in range(args.n_episodes):
            ep_seed = args.seed0 + i
            xs.append(rollout_episode(env, action_idx, policy=policy, heuristic=None, rng=rng, seed=ep_seed))
        results["policy"] = {"episode_returns": xs, "summary": summarize(xs)}

    # Evaluate heuristics
    for n in names:
        h = hmap[n]
        xs = []
        for i in range(args.n_episodes):
            ep_seed = args.seed0 + i
            xs.append(rollout_episode(env, action_idx, policy=None, heuristic=h, rng=rng, seed=ep_seed))
        results[n] = {"episode_returns": xs, "summary": summarize(xs)}

    # Print summary
    print("=== Evaluation summary (higher = worse loss, since reward = loss) ===")
    for k, v in results.items():
        s = v["summary"]
        print(f"{k:>10s} | mean={s['mean']:.6f} std={s['std']:.6f} "
              f"min={s['min']:.6f} p50={s['p50']:.6f} max={s['max']:.6f}")

    # Save
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        payload = {
            "env_config": cfg.__dict__,
            "results": results,
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to: {args.out_json}")


if __name__ == "__main__":
    main()
