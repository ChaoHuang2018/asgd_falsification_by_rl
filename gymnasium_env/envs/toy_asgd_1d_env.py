# toy_1d_env.py
# Gymnasium / SB3 toy environment: 1D ASGD with delayed workers + abstract features (norms+anchor+directional)

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional, Deque
from collections import deque
import itertools
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ----------------------------
# 1) Objective f(x) and gradient g(x)
# ----------------------------

def f_double_well(x: float) -> float:
    # same style as your motivating example: quartic double-well
    return 0.25 * (x * x - 1.0) ** 2

def g_double_well(x: float) -> float:
    # derivative: x^3 - x
    return x ** 3 - x


# ----------------------------
# 2) RunningMeanStd (optional, SB3-friendly)
# ----------------------------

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


# ----------------------------
# 3) Helper: enumerate legal delay vectors (for discrete action space)
# ----------------------------

DelayVec = Tuple[int, ...]


def all_delay_vectors(K: int, D: int, B: int) -> List[DelayVec]:
    res: List[DelayVec] = []
    for d in itertools.product(range(D + 1), repeat=K):
        if sum(d) <= B:
            res.append(tuple(int(x) for x in d))
    return res


# ----------------------------
# 4) Environment config
# ----------------------------

@dataclass
class Toy1DConfig:
    K: int = 3              # number of workers
    D: int = 10             # max delay
    B: int = 10             # total delay budget per step (<= K*D)
    eta: float = 0.2        # learning rate
    episode_len: int = 200  # horizon
    history_window: int = 10  # how many steps of *features* to stack (not x_hist)
    feature_mode: str = "raw"  # "raw" or "norms+anchor+directional"
    normalize_obs: bool = True
    x_clip_abs: float = 50.0   # terminate if |x| too large (avoid blow-ups)


# ----------------------------
# 5) Gymnasium Env
# ----------------------------

class ToyASGD1DEnv(gym.Env):
    """
    A minimal SB3 environment for delayed ASGD in 1D.

    Action:
      - Discrete over all legal delay vectors d in {0..D}^K, sum(d)<=B.

    Observation modes:
      1) feature_mode="raw":
         - observation = x_history of length D+1 (float32)
         - this is the "original state" baseline

      2) feature_mode contains "directional":
         - observation = stacked abstract features over history_window steps:
             per-step features include:
               loss f(x_t)
               |x_t|
               |agg_grad|
               per-worker |g_k(stale)|
               anchors: sign(x_t), sign(agg_grad), per-worker sign(g_k(stale))
               directional: cos(g_k(stale), agg_grad)  (K dims)
         - This matches your "norms+anchor+directional" idea.
    """
    metadata = {"render_modes": []}

    def __init__(self, cfg: Toy1DConfig):
        super().__init__()
        self.cfg = cfg
        self.K = cfg.K
        self.D = cfg.D
        self.B = cfg.B

        assert self.K >= 1
        assert self.D >= 0
        assert 0 <= self.B <= self.K * self.D

        # Precompute legal actions (avoid action masks in SB3)
        self.actions: List[DelayVec] = all_delay_vectors(self.K, self.D, self.B)
        self.action_space = spaces.Discrete(len(self.actions))

        self.use_raw = (cfg.feature_mode.strip().lower() == "raw")
        self.use_abstract = not self.use_raw
        self.use_anchor = ("anchor" in cfg.feature_mode)
        self.use_directional = ("directional" in cfg.feature_mode)
        self.use_norms = ("norm" in cfg.feature_mode) or self.use_abstract  # default yes for abstract

        # State: x history buffer (length D+1: x_{t-D}..x_t)
        self.x_hist: List[float] = []
        self.t: int = 0

        # Feature history for stacked abstract obs
        self.feat_hist: Deque[np.ndarray] = deque(maxlen=cfg.history_window)

        # Normalizers (optional)
        self.normalize_obs = cfg.normalize_obs
        if self.normalize_obs:
            self.rms = {
                "loss": RunningMeanStd(),
                "abs_x": RunningMeanStd(),
                "abs_agg": RunningMeanStd(),
            }
            self.rms_abs_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_u_theta = RunningMeanStd()
            self.rms_u_agg = RunningMeanStd()
            self.rms_u_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_cos = [RunningMeanStd() for _ in range(self.K)]
        else:
            self.rms = {}
            self.rms_abs_gk = []
            self.rms_u_theta = None
            self.rms_u_agg = None
            self.rms_u_gk = []
            self.rms_cos = []

        # Define observation space
        if self.use_raw:
            # D+1 floats
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(self.D + 1,), dtype=np.float32
            )
        else:
            per_step_dim = self._abstract_per_step_dim()
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(cfg.history_window * per_step_dim,), dtype=np.float32
            )

    def _abstract_per_step_dim(self) -> int:
        dim = 0
        # norms
        dim += 1  # loss
        dim += 1  # |x|
        dim += 1  # |agg_grad|
        dim += self.K  # per-worker |gk|
        # anchors
        if self.use_anchor:
            dim += 1  # u_theta
            dim += 1  # u_agg
            dim += self.K  # u_gk
        # directional
        if self.use_directional:
            dim += self.K  # cos(gk, agg)
        return dim

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self.t = 0

        # init x history: you can change distribution as needed
        # default: start near a basin but not exactly at minimum
        x0 = float(self.np_random.uniform(low=-1.5, high=1.5))
        self.x_hist = [x0 for _ in range(self.D + 1)]

        self.feat_hist.clear()

        # reset normalizers per episode (to mimic your "episode isolation" baseline idea)
        if self.normalize_obs:
            self.rms["loss"] = RunningMeanStd()
            self.rms["abs_x"] = RunningMeanStd()
            self.rms["abs_agg"] = RunningMeanStd()
            self.rms_abs_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_u_theta = RunningMeanStd()
            self.rms_u_agg = RunningMeanStd()
            self.rms_u_gk = [RunningMeanStd() for _ in range(self.K)]
            self.rms_cos = [RunningMeanStd() for _ in range(self.K)]

        # build initial obs
        obs = self._get_obs_from_current_state(init_fill=True)
        info = {}
        return obs, info

    def step(self, action: int):
        d = self.actions[int(action)]

        x_t = self.x_hist[-1]
        xs = [self.x_hist[-1 - dk] for dk in d]  # stale parameters
        gks = [g_double_well(xk) for xk in xs]
        agg = float(np.mean(gks))

        x_next = float(x_t - self.cfg.eta * agg)

        # update history
        self.x_hist.append(x_next)
        if len(self.x_hist) > self.D + 1:
            self.x_hist.pop(0)
        self.t += 1

        # reward: adversary wants to maximize loss
        loss_next = float(f_double_well(x_next))
        reward = loss_next

        # termination
        terminated = (abs(x_next) > self.cfg.x_clip_abs)
        truncated = (self.t >= self.cfg.episode_len)

        obs = self._get_obs_from_current_state(init_fill=False, cached=(loss_next, agg, gks, x_next))
        info = {
            "delay_vec": d,
            "x": x_next,
            "loss": loss_next,
            "agg_grad": agg,
            "gks": gks,
        }
        return obs, reward, terminated, truncated, info

    def _sign(self, x: float) -> float:
        # in 1D, anchor projection is effectively sign (with 0 handled)
        if x > 0:
            return 1.0
        if x < 0:
            return -1.0
        return 0.0

    def _cos(self, a: float, b: float) -> float:
        # cosine similarity in 1D scalars
        denom = (abs(a) * abs(b) + 1e-12)
        return float(np.clip((a * b) / denom, -1.0, 1.0))

    def _get_obs_from_current_state(self, init_fill: bool, cached=None) -> np.ndarray:
        if self.use_raw:
            return np.asarray(self.x_hist, dtype=np.float32)

        # abstract mode
        if cached is None:
            x = float(self.x_hist[-1])
            loss = float(f_double_well(x))
            # for obs we need an agg and gks, but on reset we can just use current x (delay 0 proxy)
            g0 = float(g_double_well(x))
            agg = g0
            gks = [g0 for _ in range(self.K)]
            x_next = x
        else:
            (loss, agg, gks, x_next) = cached
            x = float(x_next)

        # Build per-step features (step-level physical quantities)
        feats: List[float] = []

        # norms
        abs_x = abs(x)
        abs_agg = abs(agg)

        if self.normalize_obs:
            self.rms["loss"].update(loss)
            self.rms["abs_x"].update(abs_x)
            self.rms["abs_agg"].update(abs_agg)
            loss_n = self.rms["loss"].normalize(loss)
            abs_x_n = self.rms["abs_x"].normalize(abs_x)
            abs_agg_n = self.rms["abs_agg"].normalize(abs_agg)
        else:
            loss_n, abs_x_n, abs_agg_n = loss, abs_x, abs_agg

        feats += [loss_n, abs_x_n, abs_agg_n]

        # per-worker |gk(stale)|
        for i in range(self.K):
            abs_gk = abs(float(gks[i]))
            if self.normalize_obs:
                self.rms_abs_gk[i].update(abs_gk)
                feats.append(self.rms_abs_gk[i].normalize(abs_gk))
            else:
                feats.append(abs_gk)

        # anchors (absolute-direction in 1D)
        if self.use_anchor:
            u_theta = self._sign(x)
            u_agg = self._sign(agg)
            if self.normalize_obs:
                self.rms_u_theta.update(u_theta)
                self.rms_u_agg.update(u_agg)
                feats.append(self.rms_u_theta.normalize(u_theta))
                feats.append(self.rms_u_agg.normalize(u_agg))
            else:
                feats += [u_theta, u_agg]

            for i in range(self.K):
                u_gk = self._sign(float(gks[i]))
                if self.normalize_obs:
                    self.rms_u_gk[i].update(u_gk)
                    feats.append(self.rms_u_gk[i].normalize(u_gk))
                else:
                    feats.append(u_gk)

        # directional (relative)
        if self.use_directional:
            for i in range(self.K):
                c = self._cos(float(gks[i]), float(agg))
                if self.normalize_obs:
                    self.rms_cos[i].update(c)
                    feats.append(self.rms_cos[i].normalize(c))
                else:
                    feats.append(c)

        per_step = np.asarray(feats, dtype=np.float32)

        # history stacking
        if init_fill and len(self.feat_hist) == 0:
            for _ in range(self.cfg.history_window):
                self.feat_hist.append(per_step.copy())
        else:
            self.feat_hist.append(per_step)

        # flatten
        stacked = np.concatenate(list(self.feat_hist), axis=0).astype(np.float32)
        # if history not full yet (early steps), left-pad with first element
        if stacked.shape[0] < self.cfg.history_window * per_step.shape[0]:
            need = self.cfg.history_window * per_step.shape[0] - stacked.shape[0]
            pad = np.tile(self.feat_hist[0], reps=(need // per_step.shape[0] + 1))[:need].astype(np.float32)
            stacked = np.concatenate([pad, stacked], axis=0).astype(np.float32)

        return stacked


# ----------------------------
# 6) Minimal SB3 training snippet (optional)
# ----------------------------
if __name__ == "__main__":
    # Example: compare raw vs abstract
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        raise RuntimeError("Please install stable-baselines3 to run training demo.") from e

    # Raw state env
    env_raw = ToyASGD1DEnv(Toy1DConfig(
        feature_mode="raw",
        D=10, K=3, B=10,
        history_window=10,
        normalize_obs=False,   # raw usually no RMS
        episode_len=200,
        eta=0.2,
    ))

    # Abstract state env: norms+anchor+directional
    env_abs_dir = ToyASGD1DEnv(Toy1DConfig(
        feature_mode="norms+anchor+directional",
        D=10, K=3, B=10,
        history_window=10,
        normalize_obs=True,
        episode_len=200,
        eta=0.2,
    ))

    # Train a quick PPO on abstract env (demo)
    model = PPO("MlpPolicy", env_abs_dir, verbose=1, n_steps=1024, batch_size=256)
    model.learn(total_timesteps=50_000)

    # Quick rollout
    obs, _ = env_abs_dir.reset()
    total_r = 0.0
    for _ in range(200):
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env_abs_dir.step(a)
        total_r += float(r)
        if term or trunc:
            break
    print("Demo rollout total reward (sum loss):", total_r)
