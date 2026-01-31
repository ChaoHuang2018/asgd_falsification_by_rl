import numpy as np
import torch
from torchvision import datasets, transforms

def load_cifar10(data_dir="./data"):
    """下载并返回 torchvision 格式的 CIFAR-10 训练和测试集。"""
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_dataset  = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    return train_dataset, test_dataset

def partition_cifar10_for_workers(train_dataset, K=8, val_size=2500, random_state=42, mode='iid', dirichlet_alpha=10.0, min_per_class=0):
    """
    按照论文(Xie, C., et al., Zeno++: Robust fully asynchronous SGD. ICML.)描述：
      - 从训练集中随机抽取 val_size 作为验证集
      - 剩下部分随机分给 K 个 worker，保证各子集类别分布一致
    返回：workers_subsets (长度K，每个是index列表)，val_indices（验证集index列表）
    注意：我们的目的是找到给定配置下的最坏性能，所以
      - 用局部RandomState实现完全局部随机性，不动全局np.random
      - 验证集和worker划分都固定（只与random_state有关），保证实验复现与隔离
    """
    rng = np.random.RandomState(random_state)  # 局部随机生成器
    targets = np.array(train_dataset.targets)
    total_indices = np.arange(len(targets))
    rng.shuffle(total_indices)

    # 1. 先取出 validation set
    val_indices = total_indices[:val_size]
    train_indices = total_indices[val_size:]
    train_targets = targets[train_indices]

    
    # 2. 根据模式划分剩余训练集
    if mode.lower() == 'iid':
        # 分层K折（每个worker数据子集类别分布均衡）
        from sklearn.model_selection import StratifiedKFold
        kf = StratifiedKFold(n_splits=K, shuffle=True, random_state=random_state)
        workers_subsets = []
        for _, worker_idx in kf.split(train_indices, train_targets):
            worker_indices = train_indices[worker_idx]
            workers_subsets.append(worker_indices)
    elif mode.lower() in ('dirichlet', 'non_iid', 'noniid'):
        workers_subsets = _dirichlet_partition_indices(train_targets, K, dirichlet_alpha, rng, min_per_class=min_per_class)
        # The returned indices are relative to train_indices; map back to absolute indices
        workers_subsets = [train_indices[local_idx] for local_idx in workers_subsets]
    else:
        raise ValueError(f"Unknown partition mode: {mode} (expected 'iid' or 'dirichlet')")

    return workers_subsets, val_indices


def get_worker_dataloader(train_dataset, worker_indices, batch_size=128, shuffle=False, drop_last=True):
    """从指定 index 构造 DataLoader。"""
    subset = torch.utils.data.Subset(train_dataset, worker_indices)
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return loader

def get_validation_dataloader(train_dataset, val_indices, batch_size=256):
    subset = torch.utils.data.Subset(train_dataset, val_indices)
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)
    return loader


def _dirichlet_partition_indices(labels, K, alpha, rng, min_per_class=0):
    """
    Split indices into K parts using a Dirichlet(alpha) across classes.
    - labels: np.ndarray of shape [N]
    - K: number of workers
    - alpha: Dirichlet concentration (smaller -> more heterogeneous). Typical choices: 0.1, 0.3, 1, 10 (≈IID).
    - rng: np.random.RandomState
    - min_per_class: ensure at least this many samples per class on each worker (best-effort).
    Returns: List[List[int]] of length K.
    """
    labels = np.asarray(labels)
    classes = np.unique(labels)
    idx_by_class = {c: np.where(labels == c)[0] for c in classes}
    for c in classes:
        rng.shuffle(idx_by_class[c])

    parts = [[] for _ in range(K)]
    # For each class, draw proportions and split its indices accordingly
    for c in classes:
        idxs = idx_by_class[c].tolist()
        if len(idxs) == 0:
            continue
        # Sample proportions
        p = rng.dirichlet([alpha] * K)
        # Turn into counts
        counts = (np.array(p) * len(idxs)).astype(int)
        # Due to rounding, adjust to match total
        while counts.sum() < len(idxs):
            counts[rng.randint(0, K)] += 1
        while counts.sum() > len(idxs):
            j = rng.randint(0, K)
            if counts[j] > 0:
                counts[j] -= 1
        # Slice
        start = 0
        for k in range(K):
            take = counts[k]
            parts[k].extend(idxs[start:start+take])
            start += take

    # Optional: naive best-effort to ensure min_per_class by moving a few samples
    if min_per_class > 0:
        cls_counts = [{c:0 for c in classes} for _ in range(K)]
        for k in range(K):
            for idx in parts[k]:
                cls_counts[k][labels[idx]] += 1
        # Try to repair gross deficits (simple heuristic)
        for k in range(K):
            for c in classes:
                need = max(0, min_per_class - cls_counts[k][c])
                if need == 0:
                    continue
                # find donors
                donors = [j for j in range(K) if cls_counts[j][c] > min_per_class]
                for j in donors:
                    if need == 0:
                        break
                    # move one sample of class c from j to k
                    for m, idx in enumerate(parts[j]):
                        if labels[idx] == c:
                            parts[k].append(idx)
                            parts[j].pop(m)
                            cls_counts[k][c] += 1
                            cls_counts[j][c] -= 1
                            need -= 1
                            break

    # Shuffle within each part
    for k in range(K):
        rng.shuffle(parts[k])
    return [np.array(p, dtype=int) for p in parts]
