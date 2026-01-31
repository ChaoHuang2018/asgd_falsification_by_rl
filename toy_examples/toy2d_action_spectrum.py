#!/usr/bin/env python3
# toy2d_action_spectrum.py
import json, os
import numpy as np
from itertools import product
from typing import List, Tuple, Dict

DelayVec = Tuple[int, ...]


def enumerate_actions(K: int, D: int, B: int) -> List[DelayVec]:
    actions = []
    for d in product(range(D + 1), repeat=K):
        if sum(d) <= B:
            actions.append(tuple(int(x) for x in d))
    return actions


def weights_from_delays(d: DelayVec, M: int) -> np.ndarray:
    """
    a[m] = fraction of workers with delay=m, m=0..M
    """
    a = np.zeros(M + 1, dtype=np.float64)
    K = len(d)
    for dk in d:
        if dk <= M:
            a[dk] += 1.0 / K
    return a


def companion_matrix(a: np.ndarray, beta: float) -> np.ndarray:
    """
    System: x_{t+1} = x_t - beta * sum_{m=0..M} a[m] * x_{t-m}
    State: s_t = [x_t, x_{t-1}, ..., x_{t-M}]^T  (dim M+1)
    Then s_{t+1} = A s_t
    """
    M = len(a) - 1
    A = np.zeros((M + 1, M + 1), dtype=np.float64)

    # first row: x_{t+1} in terms of x_t, x_{t-1}, ..., x_{t-M}
    # x_{t+1} = (1 - beta*a0)*x_t + (-beta*a1)*x_{t-1} + ... + (-beta*aM)*x_{t-M}
    A[0, 0] = 1.0 - beta * a[0]
    for m in range(1, M + 1):
        A[0, m] = -beta * a[m]

    # shift rows: x_t becomes next state's x_{t-1}, etc.
    for i in range(1, M + 1):
        A[i, i - 1] = 1.0

    return A


def spectral_radius(A: np.ndarray) -> float:
    eig = np.linalg.eigvals(A)
    return float(np.max(np.abs(eig)))


def main():
    # ---- point this to your TRAIN_LOGDIR ----
    TRAIN_LOGDIR = os.environ.get("TRAIN_LOGDIR", "").strip()
    if not TRAIN_LOGDIR:
        raise SystemExit("Please set env TRAIN_LOGDIR to a run folder containing env_config.json")

    cfg_path = os.path.join(TRAIN_LOGDIR, "env_config.json")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    assert cfg.get("env_id") == "toy2d", f"Expected toy2d, got {cfg.get('env_id')}"

    K = int(cfg["K"]); D = int(cfg["D"]); B = int(cfg["B"])
    eta = float(cfg["eta"])
    lam1 = float(cfg["lambda1"]); lam2 = float(cfg["lambda2"])

    beta1 = eta * lam1  # stiff
    beta2 = eta * lam2  # flat

    actions = enumerate_actions(K, D, B)

    rows = []
    for d in actions:
        M = max(d)
        a = weights_from_delays(d, M)

        A1 = companion_matrix(a, beta1)
        A2 = companion_matrix(a, beta2)

        rho1 = spectral_radius(A1)
        rho2 = spectral_radius(A2)

        rows.append((d, sum(d), M, rho1, rho2))

    # sort by stiff-mode spectral radius
    rows.sort(key=lambda x: x[3], reverse=True)

    print(f"[cfg] K={K} D={D} B={B} eta={eta} lambda1={lam1} lambda2={lam2}")
    print(f"[beta] beta1=eta*lambda1={beta1:.6f}, beta2=eta*lambda2={beta2:.6f}")
    print(f"[actions] {len(rows)} actions\n")

    print("Top 20 by stiff-mode spectral radius rho1:")
    for i, (d, s, M, rho1, rho2) in enumerate(rows[:20], start=1):
        print(f"{i:>2d}. d={d} sum={s:>2d} M={M:>2d}  rho1={rho1:.6f}  rho2={rho2:.6f}")

    # also show where all_max=(4,3,3) permutations land
    targets = {(4,3,3), (3,4,3), (3,3,4)}
    for t in targets:
        match = [r for r in rows if r[0] == t]
        if match:
            d, s, M, rho1, rho2 = match[0]
            rank = rows.index(match[0]) + 1
            print(f"\n[all_max] d={d} rank={rank} sum={s} M={M} rho1={rho1:.6f} rho2={rho2:.6f}")

    # show (1,5,2) too
    target2 = {(1,5,2), (2,5,1), (5,1,2), (5,2,1), (1,2,5), (2,1,5)}
    for t in target2:
        match = [r for r in rows if r[0] == t]
        if match:
            d, s, M, rho1, rho2 = match[0]
            rank = rows.index(match[0]) + 1
            print(f"[1,5,2] d={d} rank={rank} sum={s} M={M} rho1={rho1:.6f} rho2={rho2:.6f}")
            break


if __name__ == "__main__":
    main()

