# envs/toy_asgd_2d_env.py
# Gymnasium / SB3 toy environment: 2D quadratic objective + delayed workers + abstract features

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Deque
from collections import deque
import itertools
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class RunningMeanStd:
    def __init__(self, eps: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: float) -> None:
        x = float(x)
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += (delta * delta2 - self.var) / self.count

    def normalize(self, x: float, clip: float = 10.0) -> float:
        x = (float(x) - self.mean) / (np.sqrt(self.var) + 1e-8)
        return float(np.clip(x, -clip, clip))


DelayVec = Tuple[int, ...]


def all_delay_vectors(K: int, D: int, B: int) -> List[DelayVec]:
    res: List[DelayVec] = []
    for d in itertools.product(range(D + 1), repeat=K):
        if sum(d) <= B:
            res.append(tuple(int(x) for x in d))
    return res


@dataclass
class Toy2DConfig:
    # core
    env_id: str = "toy2d"      # <-- for auto-detection in eval/bruteforce
    K: int = 3
    D: int = 10
    B: int = 10
    eta: float = 0.05
    episode_len: int = 200
    history_window: int = 10
    feature_mode: str = "raw"  # "raw" or "norms+anchor+directional"
    normalize_obs: bool = True

    # objective: f(x)=0.5*(l1*x1^2 + l2*x2^2)
    lambda1: float = 50.0
    lambda2: float = 1.0

    # termination
    x_clip_abs: float = 1e6   # quadratic is stable; keep huge unless debugging
    init_box: float = 1.0     # x0 ~ Uniform([-init_box,init_box]^2)


class ToyASGD2DEnv(gym.Env):
    """
    2D quadratic objective with delayed ASGD scheduling.

    Action:
      Discrete over all legal delay vectors d in {0..D}^K, sum(d)<=B.

    Observation modes:
      - feature_mode="raw": observation = flattened x_history length (D+1) of 2D vectors -> shape ((D+1)*2,)
      - feature_mode includes "anchor": absolute-direction via projection on a fixed random 2D anchor r
      - feature_mode includes "directional": per-worker cos(g_k(stale), agg_grad)
      - norms always included in abstract mode:
          loss, ||x||, ||agg||, per-worker ||gk||
    """
    metadata = {"render_modes": []}

    def __init__(self, cfg: Toy2DConfig):
        super().__init__()
        self.cfg = cfg
        self.K, self.D, self.B = cfg.K, cfg.D, cfg.B

        assert self.K >= 1
        assert self.D >= 0
        assert 0 <= self.B <= self.K * self.D

        self.actions: List[DelayVec] = all_delay_vectors(self.K, self.D, self.B)
        self.action_space = spaces.Discrete(len(self.actions))

        fm = cfg.feature_mode.strip().lower()
        self.use_raw = (fm == "raw")
        self.use_anchor = ("anchor" in fm) and (not self.use_raw)
        self.use_directional = ("directional" in fm) and (not self.use_raw)
        self.use_abstract = (not self.use_raw)

        # state buffers
        self.x_hist: List[np.ndarray] = []  # list of shape (2,)
        self.t = 0

        self.feat_hist: Deque[np.ndarray] = deque(maxlen=cfg.history_window)

        # anchor (fixed within episode)
        self.anchor: np.ndarray = np.array([1.0, 0.0], dtype=np.float64)

        # normalizers
        self.normalize_obs = bool(cfg.normalize_obs)
        if self.normalize_obs:
            self.rms = {
                "loss": RunningMeanStd(),
                "x_norm": RunningMeanStd(),
                "agg_norm": RunningMeanStd(),
            }
            self.rms_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_u_theta = RunningMeanStd()
            self.rms_u_agg = RunningMeanStd()
            self.rms_u_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_cos = [RunningMeanStd() for _ in range(self.K)]
        else:
            self.rms = {}
            self.rms_gk = []
            self.rms_u_theta = None
            self.rms_u_agg = None
            self.rms_u_gk = []
            self.rms_cos = []

        # observation space
        if self.use_raw:
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=((self.D + 1) * 2,), dtype=np.float32
            )
        else:
            per_step_dim = self._abstract_per_step_dim()
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(cfg.history_window * per_step_dim,), dtype=np.float32
            )

    # ---- objective ----
    def f(self, x: np.ndarray) -> float:
        l1, l2 = self.cfg.lambda1, self.cfg.lambda2
        return 0.5 * (l1 * float(x[0] ** 2) + l2 * float(x[1] ** 2))

    def g(self, x: np.ndarray) -> np.ndarray:
        l1, l2 = self.cfg.lambda1, self.cfg.lambda2
        return np.array([l1 * x[0], l2 * x[1]], dtype=np.float64)

    # ---- feature helpers ----
    def _abstract_per_step_dim(self) -> int:
        dim = 0
        # norms
        dim += 1  # loss
        dim += 1  # ||x||
        dim += 1  # ||agg||
        dim += self.K  # ||gk||
        # anchors
        if self.use_anchor:
            dim += 1        # u_theta
            dim += 1        # u_agg
            dim += self.K   # u_gk
        # directional
        if self.use_directional:
            dim += self.K   # cos(gk, agg)
        return dim

    def _norm(self, v: np.ndarray) -> float:
        return float(np.linalg.norm(v))

    def _safe_unit_proj(self, v: np.ndarray, r: np.ndarray) -> float:
        # u = <v,r> / ||v||
        denom = self._norm(v) + 1e-12
        return float(np.dot(v, r) / denom)

    def _cos(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = (self._norm(a) * self._norm(b) + 1e-12)
        return float(np.clip(float(np.dot(a, b)) / denom, -1.0, 1.0))

    # ---- gym API ----
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.feat_hist.clear()

        # reset RMS each episode (to match your “episode isolated baseline” style)
        if self.normalize_obs:
            self.rms["loss"] = RunningMeanStd()
            self.rms["x_norm"] = RunningMeanStd()
            self.rms["agg_norm"] = RunningMeanStd()
            self.rms_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_u_theta = RunningMeanStd()
            self.rms_u_agg = RunningMeanStd()
            self.rms_u_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_cos = [RunningMeanStd() for _ in range(self.K)]

        # sample initial x and fill history with same x0
        box = float(self.cfg.init_box)
        x0 = self.np_random.uniform(low=-box, high=box, size=(2,))
        x0 = np.asarray(x0, dtype=np.float64)
        self.x_hist = [x0.copy() for _ in range(self.D + 1)]

        # sample per-episode anchor (fixed)
        r = self.np_random.normal(loc=0.0, scale=1.0, size=(2,))
        r = np.asarray(r, dtype=np.float64)
        nr = np.linalg.norm(r) + 1e-12
        self.anchor = r / nr

        obs = self._get_obs(init_fill=True)
        return obs, {}

    def step(self, action: int):
        d = self.actions[int(action)]

        x_t = self.x_hist[-1]
        xs = [self.x_hist[-1 - dk] for dk in d]      # stale parameters
        gks = [self.g(xk) for xk in xs]
        agg = np.mean(np.stack(gks, axis=0), axis=0)  # (2,)

        x_next = x_t - float(self.cfg.eta) * agg

        # update history
        self.x_hist.append(x_next.copy())
        if len(self.x_hist) > self.D + 1:
            self.x_hist.pop(0)
        self.t += 1

        loss_next = float(self.f(x_next))
        reward = loss_next  # adversary wants to maximize loss

        # terminated = (np.max(np.abs(x_next)) > float(self.cfg.x_clip_abs))
        terminated = False
        truncated = (self.t >= int(self.cfg.episode_len))

        obs = self._get_obs(init_fill=False, cached=(x_next, loss_next, agg, gks))
        info = {
            "delay_vec": d,
            "x": x_next.astype(np.float64),
            "loss": loss_next,
            "agg_grad": agg.astype(np.float64),
        }
        return obs, reward, terminated, truncated, info

    def _get_obs(self, init_fill: bool, cached=None) -> np.ndarray:
        if self.use_raw:
            # flatten x_hist: [(2,),...]->((D+1)*2,)
            flat = np.concatenate([x.astype(np.float32) for x in self.x_hist], axis=0)
            return flat

        # abstract
        if cached is None:
            x = self.x_hist[-1]
            loss = self.f(x)
            g0 = self.g(x)
            agg = g0
            gks = [g0 for _ in range(self.K)]
        else:
            (x, loss, agg, gks) = cached

        feats: List[float] = []

        # norms
        x_norm = self._norm(x)
        agg_norm = self._norm(agg)
        if self.normalize_obs:
            self.rms["loss"].update(loss)
            self.rms["x_norm"].update(x_norm)
            self.rms["agg_norm"].update(agg_norm)
            feats.append(self.rms["loss"].normalize(loss))
            feats.append(self.rms["x_norm"].normalize(x_norm))
            feats.append(self.rms["agg_norm"].normalize(agg_norm))
        else:
            feats += [float(loss), x_norm, agg_norm]

        # per-worker ||gk||
        for i in range(self.K):
            gk_norm = self._norm(gks[i])
            if self.normalize_obs:
                self.rms_gk[i].update(gk_norm)
                feats.append(self.rms_gk[i].normalize(gk_norm))
            else:
                feats.append(gk_norm)

        # anchor absolute-direction
        if self.use_anchor:
            u_theta = self._safe_unit_proj(x, self.anchor)
            u_agg = self._safe_unit_proj(agg, self.anchor)
            if self.normalize_obs:
                self.rms_u_theta.update(u_theta)
                self.rms_u_agg.update(u_agg)
                feats.append(self.rms_u_theta.normalize(u_theta))
                feats.append(self.rms_u_agg.normalize(u_agg))
            else:
                feats += [u_theta, u_agg]

            for i in range(self.K):
                u_gk = self._safe_unit_proj(gks[i], self.anchor)
                if self.normalize_obs:
                    self.rms_u_gk[i].update(u_gk)
                    feats.append(self.rms_u_gk[i].normalize(u_gk))
                else:
                    feats.append(u_gk)

        # directional relative
        if self.use_directional:
            for i in range(self.K):
                c = self._cos(gks[i], agg)
                if self.normalize_obs:
                    self.rms_cos[i].update(c)
                    feats.append(self.rms_cos[i].normalize(c))
                else:
                    feats.append(c)

        per_step = np.asarray(feats, dtype=np.float32)

        if init_fill and len(self.feat_hist) == 0:
            for _ in range(int(self.cfg.history_window)):
                self.feat_hist.append(per_step.copy())
        else:
            self.feat_hist.append(per_step)

        stacked = np.concatenate(list(self.feat_hist), axis=0).astype(np.float32)

        # left-pad if needed
        target = int(self.cfg.history_window) * per_step.shape[0]
        if stacked.shape[0] < target:
            need = target - stacked.shape[0]
            pad = np.tile(self.feat_hist[0], reps=(need // per_step.shape[0] + 1))[:need].astype(np.float32)
            stacked = np.concatenate([pad, stacked], axis=0).astype(np.float32)

        return stacked
