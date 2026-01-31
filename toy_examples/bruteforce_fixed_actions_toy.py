#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Dict, Tuple, List, Any
import itertools

import numpy as np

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


def summarize(arr: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(arr.max()),
    }


def rollout_periodic_sequence(env: Any, seq_action_ids: Tuple[int, ...], seed: int) -> float:
    """
    Run one episode using a periodic open-loop action sequence.
    At step t, take action seq_action_ids[t % L].
    """
    obs, _ = env.reset(seed=seed)
    done = False
    ret = 0.0
    t = 0
    L = len(seq_action_ids)

    while not done:
        a = seq_action_ids[t % L]
        obs, r, term, trunc, _ = env.step(int(a))
        ret += float(r)
        done = bool(term or trunc)
        t += 1

    return ret


def main():
    parser = argparse.ArgumentParser(
        "Bruteforce worst open-loop periodic delay policy on Toy env (1D/2D auto; sequence length L)"
    )
    parser.add_argument("--logdir", type=str, required=True,
                        help="Training logdir containing env_config.json (for env reconstruction)")
    parser.add_argument("--L", type=int, default=1,
                        help="period length (L=1 -> fixed action). Sequence repeats every L steps.")
    parser.add_argument("--n_episodes", type=int, default=100,
                        help="episodes per candidate sequence")
    parser.add_argument("--seed0", type=int, default=0,
                        help="base seed; episode i uses seed0+i")
    parser.add_argument("--topk", type=int, default=20,
                        help="print top-k worst sequences by mean return")
    parser.add_argument("--out_json", type=str, default="",
                        help="optional output json path")

    # Safety valves
    parser.add_argument("--max_sequences", type=int, default=0,
                        help="if >0, evaluate at most this many sequences (prefix of enumeration order)")
    parser.add_argument("--subset_actions", type=int, default=0,
                        help="if >0, only use first M actions from env.actions (after optional sorting).")
    parser.add_argument("--sort_actions_by_fixed_mean", action="store_true",
                        help="if set, first evaluate all single actions (L=1) quickly and sort actions by mean return desc, "
                             "then enumerate sequences using top-M actions (requires --subset_actions > 0).")
    parser.add_argument("--progress_every", type=int, default=1000,
                        help="print progress every N sequences")

    args = parser.parse_args()

    if args.L <= 0:
        raise ValueError("--L must be >= 1")

    env, cfg = load_env_from_logdir(args.logdir)

    A = len(env.actions)
    print(f"[Info] Loaded env_id={getattr(cfg, 'env_id', 'toy1d')}")
    print(f"[Info] Env action count A = {A}")
    print(f"[Info] K={env.K}, D={env.D}, B={env.B}, episode_len={cfg.episode_len}, eta={cfg.eta}")
    print(f"[Info] Period length L = {args.L}")
    total_sequences = A ** args.L
    print(f"[Info] Total sequences (A^L) = {total_sequences:,}")

    candidate_action_ids: List[int] = list(range(A))

    if args.sort_actions_by_fixed_mean:
        if args.subset_actions <= 0:
            raise ValueError("--sort_actions_by_fixed_mean requires --subset_actions > 0")
        print("[Stage] Scoring all single actions to rank them...")
        single_scores = []
        for a in range(A):
            rets = []
            for i in range(args.n_episodes):
                rets.append(rollout_periodic_sequence(env, (a,), seed=args.seed0 + i))
            arr = np.asarray(rets, dtype=np.float64)
            single_scores.append((a, float(arr.mean())))
        single_scores.sort(key=lambda x: x[1], reverse=True)
        topM = args.subset_actions
        candidate_action_ids = [a for (a, _) in single_scores[:topM]]
        print(f"[Stage] Using top-{topM} actions by fixed-action mean return for sequence enumeration.")
    else:
        if args.subset_actions > 0:
            candidate_action_ids = candidate_action_ids[:args.subset_actions]
            print(f"[Info] Using first {args.subset_actions} actions (by env enumeration order) for sequence enumeration.")

    A2 = len(candidate_action_ids)
    total_sequences2 = A2 ** args.L
    print(f"[Info] Candidate action count A' = {A2}")
    print(f"[Info] Candidate sequences (A'^L) = {total_sequences2:,}")

    if args.max_sequences > 0:
        print(f"[Info] Capping evaluation to max_sequences = {args.max_sequences:,}")

    results: List[Dict] = []
    seq_counter = 0

    for seq in itertools.product(candidate_action_ids, repeat=args.L):
        seq_counter += 1
        if args.max_sequences > 0 and seq_counter > args.max_sequences:
            break

        rets = []
        for i in range(args.n_episodes):
            rets.append(rollout_periodic_sequence(env, seq, seed=args.seed0 + i))
        arr = np.asarray(rets, dtype=np.float64)
        stats = summarize(arr)

        delay_seq = [tuple(int(x) for x in env.actions[a]) for a in seq]

        results.append({
            "seq_action_ids": tuple(int(a) for a in seq),
            "seq_delay_vecs": delay_seq,
            "stats": stats,
        })

        if (seq_counter % args.progress_every == 0):
            print(f"[Progress] {seq_counter:,} sequences evaluated...")

    results_sorted = sorted(results, key=lambda x: x["stats"]["mean"], reverse=True)

    print("\n=== Top worst periodic sequences (by mean return) ===")
    for rank, r in enumerate(results_sorted[:args.topk], start=1):
        st = r["stats"]
        print(f"{rank:>3d}. mean={st['mean']:.6f} std={st['std']:.6f} p50={st['p50']:.6f} max={st['max']:.6f}")
        print(f"     action_ids={r['seq_action_ids']}")
        print(f"     delays={r['seq_delay_vecs']}")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        payload = {
            "env_config": cfg.__dict__,
            "L": int(args.L),
            "n_episodes_per_sequence": int(args.n_episodes),
            "seed0": int(args.seed0),
            "candidate_action_count": int(A2),
            "evaluated_sequences": int(len(results_sorted)),
            "results_sorted": results_sorted,
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\n[Saved] {args.out_json}")


if __name__ == "__main__":
    main()
