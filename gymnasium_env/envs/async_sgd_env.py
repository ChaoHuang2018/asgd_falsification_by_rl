import gymnasium as gym
from gymnasium import spaces

import numpy as np

class RunningMeanStd:
    def __init__(self, eps=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: float):
        # Welford update
        self.count += 1.0
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += delta * delta2

    @property
    def std(self):
        return (self.var / max(self.count - 1.0, 1.0)) ** 0.5

    def normalize(self, x: float, eps=1e-8):
        return (x - self.mean) / (self.std + eps)

def _deterministic_sparse_anchor(d, step=97, phase=0.1234):
    """纯确定性锚：按固定步长 step 选取索引；用 sin 函数给出 ±1（与 seed 无关）。"""
    idx = np.arange(0, d, step, dtype=np.int64)
    v = np.zeros(d, dtype=np.float32)
    signs = np.sign(np.sin((idx + 1) * 0.6180339887 + phase)).astype(np.float32)
    signs[signs == 0] = 1.0
    v[idx] = signs
    n = np.linalg.norm(v)
    return v / (n + 1e-8)

def _get_anchors(param_dim: int):
    r_theta = _deterministic_sparse_anchor(param_dim, step=97,  phase=0.1234)
    r_grad  = _deterministic_sparse_anchor(param_dim, step=127, phase=0.5678)
    return r_theta, r_grad

import numpy as np
from collections import deque
import torch
import torch.nn as nn
import numpy as np
import random
from gymnasium import spaces

# 两个模型类
from models.cnn_cifar import SimpleCNN
from models.nano_gpt_wrapper import NanoGPTWrapper
from utils.data_utils import get_worker_dataloader, get_validation_dataloader
from utils.nano_gpt_data_utils import get_worker_dataloader_shakespeare, get_validation_dataloader_shakespeare
from gymnasium_env.wrappers.action_postprocess import action_postprocess

class WorkerSim:
    """单个worker的仿真器，负责本地数据batch/epoch管理，兼容CNN和GPT两类数据集"""
    def __init__(self, dataset, batch_size=128, is_gpt=False, device=None, worker_id=None, local_seed=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.is_gpt = is_gpt
        self.device = device or torch.device("cpu")
        self.worker_id = worker_id
        self.local_seed = local_seed
        self.reset_dataloader()
        self.epoch_count = 0

    def reset_dataloader(self):
        g = torch.Generator()
        if self.local_seed is not None:
            g.manual_seed(self.local_seed)
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset, batch_size=self.batch_size, shuffle=True, drop_last=False, generator=g)
        self.iterator = iter(self.dataloader)

    def get_next_batch(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.epoch_count += 1
            # print(f"Worker {self.worker_id}: epoch_count = {self.epoch_count}")
            self.reset_dataloader()
            batch = next(self.iterator)
        # batch 可能是 Tensor, list, tuple, dict
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        elif isinstance(batch, (list, tuple)):
            return [x.to(self.device) for x in batch]
        elif isinstance(batch, dict):
            return {k: v.to(self.device) for k, v in batch.items()}
        else:
            raise ValueError("Unknown batch type:", type(batch))
        return batch

class AsyncSGDEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, 
                 model_class, 
                 train_dataset, 
                 worker_indices, 
                 val_indices,
                 train_loader=None,
                 val_loader=None,
                 device=None, 
                 model_type='cnn',
                 target_epoch=200,
                 target_steps=5000,
                 batch_size=128,
                 val_size=2500,
                 val_frac=0.1,
                 max_delay=10,
                 delay_budget=30,
                 window=10,
                 reward_smooth_window=1,
                 reward_type="loss",
                 K=10, 
                 lr=0.1,
                 rho=0.002,
                 epsilon=0.1,
                 action_type="discrete", 
                 use_worker_loss_in_embedding=False, 
                 feature_mode='norms',
                 beta=1.0,
                 seed=None):
        super().__init__()
        self.K = K
        print("K: "+str(self.K))
        self.max_delay = max_delay
        self.window = window
        self.reward_type = reward_type
        self.target_epoch = target_epoch
        self.target_steps = target_steps
        self.train_loader = train_loader
        self.reward_smooth_window = reward_smooth_window
        self.recent_server_losses = []
        # self.val_loader = val_loader
        self.batch_size = batch_size
        self.val_size = val_size
        self.val_frac = val_frac
        self.action_type = action_type
        self.delay_budget = delay_budget
        self.global_seed = seed if seed is not None else np.random.randint(1e9)
        self.feature_mode = (feature_mode or 'norms') if isinstance(feature_mode, str) else 'norms'
        
        self.use_anchors = ('anchors' in feature_mode)
        self.num_anchors = 1  # 固定锚：只用一组 (r_theta, r_grad)
        self._anchor_theta = None
        self._anchor_grad = None
        self._last_agg_grad_norm = 0.0
        self._last_u_agg = 0.0
        self._last_u_theta = 0.0

        self.use_directional = ('directional' in self.feature_mode)
        # directional (relative) caches: cos(g_k(stale), agg_grad)
        self._last_cos_gk_agg = [0.0 for _ in range(self.K)]
        self.dir_rms_cos_gk_agg = [RunningMeanStd() for _ in range(self.K)]


        self.episode_id = 0
        self.model_type = model_type.lower()
        self.lr = lr
        self.device = device or torch.device("cpu")
        self.use_worker_loss_in_embedding = use_worker_loss_in_embedding
        self.beta = beta
        self.server_loss_rms = RunningMeanStd()

        self.val_ptr = 0

        if self.action_type == "discrete":
            self.action_space = spaces.MultiDiscrete([max_delay+1]*K)
        elif self.action_type == "continuous":
            self.action_space = spaces.Box(low=0.0, high=float(max_delay), shape=(K,), dtype=np.float32)
        else:
            raise ValueError(f"Unsupported action_type: {action_type}")
        
        # 只用server loss，而不是worker losses
        self.embedding_dim = self._compute_embedding_dim()
        # self.history = np.zeros((self.window, self.embedding_dim), dtype=np.float32)
        
        # 状态归一化
        self.param_norm_stats = {"mean": 0.0, "std": 1.0}
        self.grad_norm_stats = {"mean": np.zeros(self.K), "std": np.ones(self.K)}
        self.loss_stats = {"mean": np.zeros(self.K), "std": np.ones(self.K)}
        self.stats_update_count = 0
        self.stats_update_window = 1000  # 用最近1000步统计，或者更大
        self.param_norm_hist = []
        self.grad_norm_hist = [[] for _ in range(self.K)]
        self.loss_hist = [[] for _ in range(self.K)]

        self.dir_rms = {
            "u_theta": RunningMeanStd(),
            "u_agg": RunningMeanStd(),
            "agg_grad_norm": RunningMeanStd(),
        }
        # per-worker rms (K workers)
        self.dir_rms_u_gk = [RunningMeanStd() for _ in range(K)]



        # 初始化worker仿真器
        self.workers = []
        if self.model_type == 'cnn':
            for i, idxs in enumerate(worker_indices):
                worker_dataset = torch.utils.data.Subset(train_dataset, idxs)
                local_seed=self.global_seed + i + self.episode_id*100
                self.workers.append(WorkerSim(worker_dataset, batch_size=self.batch_size, is_gpt=False, device=self.device, worker_id=i, local_seed=local_seed))
        elif self.model_type == 'gpt':
            for i, idxs in enumerate(worker_indices):
                # train_dataset应是完整文本, idxs是token indices
                from utils.nano_gpt_data_utils import CharDataset
                # 传入的train_dataset其实是text和tokenizer打包dict
                text, tokenizer, block_size = train_dataset['text'], train_dataset['tokenizer'], train_dataset['block_size']
                worker_dataset = CharDataset(text, idxs, tokenizer, block_size)
                local_seed=self.global_seed + i + self.episode_id*100
                self.workers.append(WorkerSim(worker_dataset, batch_size=self.batch_size, is_gpt=True, device=self.device, worker_id=i, local_seed=local_seed))
        else:
            raise ValueError("Unknown model_type")

        # 初始化worker模型副本
        self.worker_models = [model_class().to(self.device) for _ in range(K)]

        # 初始化梯度历史，参数历史，loss历史
        self.grad_histories = [deque(maxlen=max_delay+1) for _ in range(K)]
        self.param_histories = [deque(maxlen=max_delay+1) for _ in range(K)]
        self.loss_histories = [deque(maxlen=max_delay+1) for _ in range(K)]

        # 服务器全局参数
        self.global_model = model_class().to(self.device)

        
        # 状态空间：server loss, norm of server model parameter, norm of grad of each worker within window
        # self.observation_space = spaces.Box(
        #     low=-np.inf, high=np.inf, shape=(window*(K+2),), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.embedding_dim * self.window,),
            dtype=np.float32
        )

        self.cur_step = 0
        self.history = deque(maxlen=window)

        # 加载val set dataloader
        if self.model_type == 'cnn':
            self.val_loader = get_validation_dataloader(train_dataset, val_indices, batch_size=256)
        else:
            # train_dataset需携带tokenizer/block_size
            text, tokenizer, block_size = train_dataset['text'], train_dataset['tokenizer'], train_dataset['block_size']
            self.val_loader = get_validation_dataloader_shakespeare(text, val_indices, tokenizer, block_size)
        self.val_iter = iter(self.val_loader)

        # 不仅不是用固定mini-batch，每个reset还会打乱
        # 用local_seed初始化随机数生成器
        self._val_rng = np.random.RandomState(self.global_seed + self.episode_id)  
        self.val_batches = list(self.val_loader)

        print(f"RL embedding shape: {self.window} * {self.embedding_dim}, use_worker_loss_in_embedding={self.use_worker_loss_in_embedding}")

    def reset(self, seed=None, options=None):
        # 打乱val batch，重置采样指针
        self._val_rng = np.random.RandomState(self.global_seed + self.episode_id)
        # local seed 用于重置CNN/GPT模型参数
        if seed is not None:
            self.global_seed = seed
        local_seed = self.global_seed + self.episode_id
        torch_gen = torch.Generator(device=self.device)
        torch_gen.manual_seed(local_seed)
        self.global_model.apply(lambda m: self._init_weights(m, generator=torch_gen))
        # print("Check if random init truely applies.")
        # print(self.global_model.conv1.weight.data.view(-1)[0].item())
        self.val_ptr = 0
        for worker in self.workers:
            worker.epoch_count = 0
            worker.reset_dataloader()
        for wm in self.worker_models:
            wm.load_state_dict(self.global_model.state_dict())
        # 固定锚：与 seed 无关
        if self.use_anchors:
            theta_dim = self.global_model.get_params_vector().numel()
            r_theta, r_grad = _get_anchors(theta_dim)
            self._anchor_theta = [torch.from_numpy(r_theta).to(self.device)]
            self._anchor_grad  = [torch.from_numpy(r_grad).to(self.device)]
        else:
            self._anchor_theta, self._anchor_grad = None, None
        self.cur_step = 0
        for gq, pq, lq in zip(self.grad_histories, self.param_histories, self.loss_histories):
            gq.clear(); pq.clear(); lq.clear()
        self.history.clear()
        for _ in range(self.window):
            obs = np.zeros(self.embedding_dim, dtype=np.float32)
            self.history.append(obs)
        self._last_u_agg = 0.0
        self._last_u_theta = 0.0
        # reset normalization stats to keep episodes independent
        self.server_loss_rms = RunningMeanStd()
        self.dir_rms["u_theta"] = RunningMeanStd()
        self.dir_rms["u_agg"] = RunningMeanStd()
        self.dir_rms["agg_grad_norm"] = RunningMeanStd()
        self.dir_rms_u_gk = [RunningMeanStd() for _ in range(self.K)]

        self.recent_server_losses = []

        self.episode_id += 1
        return self._get_state(), {}

    def _init_weights(self, m, generator=None):
        # Linear/Conv2d: Kaiming
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, generator=generator)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # Embedding: Normal
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02, generator=generator)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.zeros_(m.bias)
        # LayerNorm: gamma=1, beta=0
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        # BatchNorm: gamma=1, beta=0
        elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        # MultiheadAttention权重（兼容transformer/gpt）
        elif hasattr(nn, "MultiheadAttention") and isinstance(m, nn.MultiheadAttention):
            # PyTorch的MultiheadAttention有in_proj_weight、out_proj.weight等
            if hasattr(m, 'in_proj_weight'):
                nn.init.xavier_uniform_(m.in_proj_weight, generator=generator)
            if hasattr(m, 'in_proj_bias') and m.in_proj_bias is not None:
                nn.init.zeros_(m.in_proj_bias)
            if hasattr(m, 'out_proj'):
                nn.init.xavier_uniform_(m.out_proj.weight, generator=generator)
                if m.out_proj.bias is not None:
                    nn.init.zeros_(m.out_proj.bias)
        # 可扩展其它自定义层


    def step(self, action):
        # 对RL输出动作做后处理，保证合法
        action = action_postprocess(
            action, 
            max_delay=self.max_delay, 
            budget=self.delay_budget, 
            action_space=self.action_space
        )
        # 聚合梯度
        grads = []
        for i, delay in enumerate(action):
            if len(self.grad_histories[i]) > delay:
                grad = self.grad_histories[i][-1-delay]
            else:
                grad = torch.zeros_like(self.global_model.get_params_vector())
            grads.append(grad)
        agg_grad = torch.stack(grads).mean(dim=0)
        
        if self.use_anchors and (self._anchor_grad is not None):
            a_grad = self._anchor_grad[0]
            ng = agg_grad.norm(p=2).item() + 1e-12
            self._last_u_agg = float((agg_grad @ a_grad).item() / ng)
        else:
            self._last_u_agg = 0.0

        try:
            self._last_agg_grad_norm = float(agg_grad.norm(p=2).item())
        except Exception:
            self._last_agg_grad_norm = float(torch.linalg.norm(agg_grad).item())
        
        # update running stats for normalization
        self.dir_rms["u_agg"].update(self._last_u_agg)
        self.dir_rms["agg_grad_norm"].update(float(self._last_agg_grad_norm))

        # ---- directional embedding: cache cos(g_k(stale), agg_grad) at step-level ----
        if self.use_directional:
            with torch.no_grad():
                agg = agg_grad
                agg_n = float(agg.norm(p=2).item()) + 1e-12
                for i in range(self.K):
                    g = grads[i]
                    # grads[i] is already the stale gradient selected by action
                    if g is None:
                        c = 0.0
                    else:
                        gn = float(g.norm(p=2).item()) + 1e-12
                        # cosine similarity
                        c = float((g @ agg).item() / (gn * agg_n))
                        # numerical safety (optional)
                        if c > 1.0: c = 1.0
                        if c < -1.0: c = -1.0
                    self._last_cos_gk_agg[i] = c
                    self.dir_rms_cos_gk_agg[i].update(c)
        # --------------------------------------------------------------------------



        if self.model_type == 'cnn':
            # 全局参数SGD更新
            self.global_model.apply_grad(agg_grad, lr=self.lr)
        else:
            # 假设聚合梯度为 agg_grad（与原逻辑一致）
            self.global_model.optimizer.zero_grad()
            pointer = 0
            for param in self.global_model.model.parameters():
                num = param.numel()
                grad = agg_grad[pointer:pointer+num].view_as(param)
                param.grad = grad.clone()
                pointer += num
            # 然后直接用AdamW optimizer step
            self.global_model.optimizer.step()

        # ---- absolute-direction baseline: cache u_theta at step-level ----
        if self.use_anchors and (self._anchor_theta is not None):
            with torch.no_grad():
                theta = self.global_model.get_params_vector()
                theta = theta if isinstance(theta, torch.Tensor) else torch.from_numpy(theta).to(self.device)
                theta_n = theta / (theta.norm(p=2) + 1e-12)
                a_theta = self._anchor_theta[0]
                self._last_u_theta = float((theta_n @ a_theta).item())
        else:
            self._last_u_theta = 0.0

        self.dir_rms["u_theta"].update(self._last_u_theta)
# ---------------------------------------------------------------


        # 同步到所有worker模型
        for wm in self.worker_models:
            wm.load_state_dict(self.global_model.state_dict())
        # 固定锚：与 seed 无关
        # if self.use_anchors:
        #     theta_dim = self.global_model.get_params_vector().numel()
        #     r_theta, r_grad = _get_anchors(theta_dim)
        #     self._anchor_theta = [torch.from_numpy(r_theta).to(self.device)]
        #     self._anchor_grad  = [torch.from_numpy(r_grad).to(self.device)]
        # else:
        #     self._anchor_theta, self._anchor_grad = None, None

        # 每个worker本地SGD，获取新梯度/loss并更新历史
        worker_losses_step = []
        for i, (wm, worker_sim) in enumerate(zip(self.worker_models, self.workers)):
            batch = worker_sim.get_next_batch()
            if self.model_type == 'gpt':
                batch_idx, batch_targets = batch
                grad, loss = wm.compute_grad_and_loss(batch_idx, batch_targets)
            else:
                batch_x, batch_y = batch
                grad, loss = wm.compute_grad_and_loss(batch_x, batch_y)
            self.grad_histories[i].append(grad)
            self.param_histories[i].append(wm.get_params_vector().detach().clone())
            self.loss_histories[i].append(loss)
            worker_losses_step.append(loss)

        # 状态更新. 拼embedding入history
        # embedding, param_norm, grad_norms, losses = self._get_embedding(return_raw=True)
        # self.history.append(embedding)
        # obs = self._get_state()

        # 估计reward. 
        # 1. 用val mini-batch计算global_model的loss。
        # try:
        #     val_batch = next(self.val_iter)
        # except StopIteration:
        #     self.val_iter = iter(self.val_loader)
        #     val_batch = next(self.val_iter)
        
        # 每步用固定随机顺序的val batch
        batch_idx = self._val_rng.randint(len(self.val_batches))
        val_batch = self.val_batches[batch_idx]

        # 每步用固定顺序的val batch
        # num_val_batches = len(self.val_batches)
        # val_batch = self.val_batches[self.val_ptr]
        # self.val_ptr = (self.val_ptr + 1) % num_val_batches

        if self.model_type == 'gpt':
            batch_idx, batch_targets = val_batch
            batch_idx = batch_idx.to(next(self.global_model.parameters()).device)
            batch_targets = batch_targets.to(next(self.global_model.parameters()).device)
            # print("Val batch_targets min/max:", batch_targets.min().item(), batch_targets.max().item())
            # print("Vocab size:", self.global_model.config.vocab_size)
            # print("batch_targets shape:", batch_targets.shape)
            # print("Example batch_targets:", batch_targets.flatten()[:20].tolist())
            with torch.no_grad():
                logits, loss = self.global_model(batch_idx, batch_targets)
                # print("logits stats: min", logits.min().item(), "max", logits.max().item(), "mean", logits.mean().item(), "std", logits.std().item())
                # print("logits shape:", logits.shape)
                # # 额外：打印第一条softmax分布
                # softmax0 = torch.softmax(logits[0,0], dim=0)
                # print("first token softmax:", softmax0.cpu().numpy())
                # print("softmax0 sum:", softmax0.sum().item())
                # exit(0)
                server_loss = loss.item()
        else:
            batch_x, batch_y = val_batch
            batch_x = batch_x.to(next(self.global_model.parameters()).device)
            batch_y = batch_y.to(next(self.global_model.parameters()).device)
            with torch.no_grad():
                logits = self.global_model(batch_x)
                server_loss = torch.nn.functional.cross_entropy(logits, batch_y).item()

        # 使用固定val batch
        # if self.model_type == 'gpt':
        #     batch_idx, batch_targets = self.fixed_val_batch
        #     batch_idx = batch_idx.to(next(self.global_model.parameters()).device)
        #     batch_targets = batch_targets.to(next(self.global_model.parameters()).device)
        #     with torch.no_grad():
        #         logits, loss = self.global_model(batch_idx, batch_targets)
        #         server_loss = loss.item()
        # else:
        #     batch_x, batch_y = self.fixed_val_batch
        #     batch_x = batch_x.to(next(self.global_model.parameters()).device)
        #     batch_y = batch_y.to(next(self.global_model.parameters()).device)
        #     with torch.no_grad():
        #         logits = self.global_model(batch_x)
        #         server_loss = torch.nn.functional.cross_entropy(logits, batch_y).item()

        # 估计reward. 最坏轨迹为正server_loss
        # reward = server_loss  

        # 平滑reward
        self.recent_server_losses.append(server_loss)
        if len(self.recent_server_losses) > self.reward_smooth_window:
            self.recent_server_losses.pop(0)
        smoothed_server_loss = sum(self.recent_server_losses) / len(self.recent_server_losses)
        reward = smoothed_server_loss

        self.server_loss_rms.update(float(smoothed_server_loss))


        if (self.cur_step == self.target_steps - 1):
            reward = self.beta * smoothed_server_loss

        # 根据是否使用worker loss解包
        res = self._get_embedding(smoothed_server_loss, self._last_agg_grad_norm, return_raw=True)
        if ('worker_loss' in self.feature_mode):
            embedding, param_norm, grad_norms, losses = res
        else:
            embedding, param_norm, grad_norms = res

        self.history.append(embedding)
        obs = self._get_state()
        

        # 其它返回
        # WorkerSim.get_next_batch()每次遍历完本地数据自动+1
        worker_epochs = [w.epoch_count for w in self.workers]
        # 全局epoch定义为所有worker最小本地epoch
        self.global_epoch = min(worker_epochs)

        self.cur_step += 1

        # 终止条件
        if self.model_type == 'gpt' and self.target_steps is not None:
            terminated = self.cur_step >= self.target_steps
        else:
            terminated = self.global_epoch >= self.target_epoch
        if terminated:
            print("Done at step", self.cur_step)
            print("Worker epochs:", [w.epoch_count for w in self.workers])
        truncated = False
        info = {
            "server_loss": server_loss,
            "smoothed_server_loss": smoothed_server_loss,
            "epoch": self.global_epoch,
            "reward": reward,
            "param_norm": self.global_model.get_param_norm(),
            # "mean_grad_norm": np.mean(grad_norms),
            "mean_worker_loss": float(np.mean(worker_losses_step)) if len(worker_losses_step) else 0.0
}
        return obs, reward, terminated, truncated, info

    def _get_state(self):
        # self.history为窗口deque，每个元素为embedding
        if len(self.history) < self.window:
            pad = [np.zeros(self.embedding_dim, dtype=np.float32)] * (self.window - len(self.history))
            state = pad + list(self.history)
        else:
            state = list(self.history)
        return np.concatenate(state, axis=0)
    
    """
    Returns:
        if use_worker_loss_in_embedding:
            (embedding: np.ndarray, param_norm: float, grad_norms: list, losses: list)
        else:
            (embedding: np.ndarray, param_norm: float, grad_norms: list)
    """
    def _get_embedding(self, server_val_loss, agg_grad_norm, return_raw=False):
        # 当前模型参数范数
        param_norm = self.global_model.get_param_norm()
        # K个worker最新梯度范数
        grad_norms = []
        for i in range(self.K):
            if len(self.grad_histories[i]) > 0:
                grad_vec = self.grad_histories[i][-1]
                grad_norm = np.linalg.norm(grad_vec) if isinstance(grad_vec, np.ndarray) else grad_vec.norm().item()
            else:
                grad_norm = 0.0
            grad_norms.append(grad_norm)
        
        # K个worker最新loss
        losses = []
        for i in range(self.K):
            if len(self.loss_histories[i]) > 0:
                losses.append(self.loss_histories[i][-1])
            else:
                losses.append(0.0)

        # 归一化
        # 2. 收集到历史统计池
        self.param_norm_hist.append(param_norm)
        for i in range(self.K):
            self.grad_norm_hist[i].append(grad_norms[i])
            self.loss_hist[i].append(losses[i])
        self.stats_update_count += 1

        # 3. 周期性更新均值和方差
        if self.stats_update_count % self.stats_update_window == 0 or self.stats_update_count <= self.stats_update_window:
            # 只用最近window步
            p_hist = self.param_norm_hist[-self.stats_update_window:]
            self.param_norm_stats["mean"] = np.mean(p_hist)
            self.param_norm_stats["std"] = np.std(p_hist) + 1e-6
            for i in range(self.K):
                g_hist = self.grad_norm_hist[i][-self.stats_update_window:]
                l_hist = self.loss_hist[i][-self.stats_update_window:]
                self.grad_norm_stats["mean"][i] = np.mean(g_hist)
                self.grad_norm_stats["std"][i] = np.std(g_hist) + 1e-6
                self.loss_stats["mean"][i] = np.mean(l_hist)
                self.loss_stats["std"][i] = np.std(l_hist) + 1e-6

        # 4. 做z-score标准化
        norm_param_norm = (param_norm - self.param_norm_stats["mean"]) / self.param_norm_stats["std"]
        norm_grad_norms = [
            (g - self.grad_norm_stats["mean"][i]) / self.grad_norm_stats["std"][i]
            for i, g in enumerate(grad_norms)
        ]
        norm_losses = [
            (l - self.loss_stats["mean"][i]) / self.loss_stats["std"][i]
            for i, l in enumerate(losses)
        ]

        # 拼接
        # embedding = [param_norm] + norm_grad_norms + norm_losses
        # if return_raw:
        #     return np.array(embedding, dtype=np.float32), param_norm, grad_norms, losses
        # else:
        #     return np.array(embedding, dtype=np.float32)

        # 标准化server_val_loss
        server_val_loss = self.server_loss_rms.normalize(float(server_val_loss))
        
        # 用server loss而不是worker loss + 加入聚合梯度范数
        agg_grad_norm = self.dir_rms["agg_grad_norm"].normalize(float(agg_grad_norm))
        embedding = [server_val_loss, norm_param_norm] + norm_grad_norms + [agg_grad_norm]

        if ('worker_loss' in self.feature_mode):
            embedding += norm_losses  # 拼接K个worker的标准化loss

        # 锚向量特征（固定）
        if self.use_anchors and (self._anchor_theta is not None) and (self._anchor_grad is not None):
            with torch.no_grad():
                # theta = self.global_model.get_params_vector()
                # theta = theta if isinstance(theta, torch.Tensor) else torch.from_numpy(theta).to(self.device)
                # theta_n = theta / (theta.norm(p=2) + 1e-12)

                # 单组锚
                # a_theta = self._anchor_theta[0]
                a_grad  = self._anchor_grad[0]
                # u_theta = float((theta_n @ a_theta).item())
                # u_gbar  = float((gbar_n  @ a_grad ).item())
                # u_gbar = getattr(self, "_last_u_agg", 0.0)

                # u_theta
                u_theta = self.dir_rms["u_theta"].normalize(getattr(self, "_last_u_theta", 0.0))

                # u_agg (你修复后的，从缓存读)
                u_agg = getattr(self, "_last_u_agg", 0.0)
                # 注意：u_agg 的 rms 已在 step() 更新过；这里直接 normalize
                u_agg = self.dir_rms["u_agg"].normalize(u_agg)

                # agg_grad_norm
                # agn = float(getattr(self, "_last_agg_grad_norm", 0.0))
                # agn = self.dir_rms["agg_grad_norm"].normalize(agn)

                # 每个worker对锚的平均余弦（这里就一维）
                u_gk_means = []
                for i in range(self.K):
                    if len(self.grad_histories[i]) > 0:
                        g = self.grad_histories[i][-1]
                        g = g if isinstance(g, torch.Tensor) else torch.from_numpy(g).to(self.device)
                        g_n = g / (g.norm(p=2) + 1e-12)
                        u = float((g_n @ a_grad).item())
                    else:
                        u = 0.0

                    # update + normalize (per-worker)
                    self.dir_rms_u_gk[i].update(u)
                    u = self.dir_rms_u_gk[i].normalize(u)
                    u_gk_means.append(u)

                embedding += [u_theta, u_agg] + u_gk_means

        # directional features: cos(g_k(stale), agg_grad)
        if self.use_directional:
            cos_feats = []
            for i in range(self.K):
                c = getattr(self, "_last_cos_gk_agg", [0.0]*self.K)[i]
                # rms already updated in step(); here only normalize
                c = self.dir_rms_cos_gk_agg[i].normalize(float(c))
                cos_feats.append(c)
            embedding += cos_feats


        if return_raw:
            if ('worker_loss' in self.feature_mode):
                return np.array(embedding, dtype=np.float32), param_norm, grad_norms, losses
            else:
                return np.array(embedding, dtype=np.float32), param_norm, grad_norms
        else:
            return np.array(embedding, dtype=np.float32)

    def eval_training_loss(self, batch_size=256):
        # 用全部训练集评估global_model的loss
        self.global_model.eval()
        total_loss, total_count = 0, 0
        loss_fn = self.criterion if hasattr(self, "criterion") else torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            for batch in self.train_loader:   # 需保证train_loader遍历全部训练数据
                x, y = batch if self.model_type == "cnn" else (batch[0], batch[1])
                x, y = x.to(self.device), y.to(self.device)
                if self.model_type == "cnn":
                    output = self.global_model(x)
                    loss = loss_fn(output, y)
                    total_loss += loss.item() * x.size(0)
                    total_count += x.size(0)
                else:  # gpt
                    logits = self.global_model(x, y)[0]   # logits: [B, T, V]
                    # y: [B, T]
                    vocab_size = logits.size(-1)
                    loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))
                    total_loss += loss.item() * x.size(0) * x.size(1)
                    total_count += x.size(0) * x.size(1)
        self.global_model.train()
        return total_loss / total_count

    def eval_val_accuracy(self, batch_size=256):
        # 用val集计算accuracy
        self.global_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in self.val_loader:
                x, y = batch if self.model_type == "cnn" else (batch[0], batch[1])
                x, y = x.to(self.device), y.to(self.device)
                if self.model_type == "cnn":
                    logits = self.global_model(x)
                    preds = logits.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.numel()
                else:  # gpt
                    logits = self.global_model(x, y)[0]   # logits: [B, T, V]
                    preds = logits.argmax(dim=-1)         # preds: [B, T]
                    correct += (preds == y).sum().item()
                    total += y.numel()
        self.global_model.train()
        return correct / total

    def eval_val_loss(self, batch_size=256):
        """
        用val集计算global_model的平均cross-entropy loss
        与官方nanoGPT一致，适配CNN和GPT
        """
        self.global_model.eval()
        total_loss, total_count = 0, 0
        device = next(self.global_model.parameters()).device
        loss_fn = self.criterion if hasattr(self, "criterion") else torch.nn.CrossEntropyLoss()
        with torch.no_grad():
            for batch in self.val_loader:
                x, y = batch if self.model_type == "cnn" else (batch[0], batch[1])
                x, y = x.to(device), y.to(device)
                if self.model_type == "cnn":
                    logits = self.global_model(x)
                    loss = loss_fn(logits, y)
                    total_loss += loss.item() * x.size(0)
                    total_count += x.size(0)
                else:  # gpt
                    logits = self.global_model(x, y)[0]  # logits: [B, T, V]
                    vocab_size = logits.size(-1)
                    loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))
                    total_loss += loss.item() * x.size(0) * x.size(1)
                    total_count += x.size(0) * x.size(1)
        self.global_model.train()
        return total_loss / total_count

    def update_history(self, summary_embedding):
        assert isinstance(summary_embedding, np.ndarray)
        assert summary_embedding.shape[0] == self.embedding_dim
        self.history.append(summary_embedding.copy())  # deque插入类型安全

    
    def _compute_embedding_dim(self):
        # 假设原有 embedding_dim = base_dim
        base_dim = 3 + self.K  # +1 for agg_grad_norm
        if ('worker_loss' in self.feature_mode):
            base_dim += self.K  # 加上每worker的loss
        if self.use_anchors:
            base_dim += 2 + self.K  # u_theta(1) + u_agg(1) + u_gk_means(K)
        if ('directional' in self.feature_mode):
            base_dim += self.K  # K cos features: cos(g_k(stale), agg_grad)

        return base_dim


    def render(self):
        pass

    def close(self):
        pass
