import numpy as np
import gymnasium as gym

def action_postprocess(action, max_delay, budget, action_space=None):
    action = np.array(action)
    K = len(action)
    # 判断动作是否整数类型
    if action_space is not None and isinstance(action_space, gym.spaces.MultiDiscrete):
        total = np.sum(action)
        if total <= budget:
            return action
        # soft scaling + round
        scaled = action * (budget / total)
        floored = np.floor(scaled)
        rest = scaled - floored
        int_action = floored.astype(int)
        # 按剩余budget分配到最大rest
        residue = int(budget - np.sum(int_action))
        if residue > 0:
            idx = np.argsort(-rest)  # 从大到小
            for i in idx[:residue]:
                int_action[i] += 1
        return int_action
    else:
        # Box空间输出，已在[0, max_delay]，只需离散化+budget
        action = np.round(action).astype(int)
        total = np.sum(action)
        if total <= budget:
            return action
        total = np.sum(action)
        action = action * (budget / total)
        floored = np.floor(action)
        rest = action - floored
        int_action = floored.astype(int)
        residue = int(budget - np.sum(int_action))
        if residue > 0:
            idx = np.argsort(-rest)
            for i in idx[:residue]:
                int_action[i] += 1
        int_action = np.clip(int_action, 0, max_delay)
        return int_action

