import os
import requests
import numpy as np
import torch

def download_shakespeare(data_dir="./data"):
    """下载tiny shakespeare到本地"""
    os.makedirs(data_dir, exist_ok=True)
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    out_path = os.path.join(data_dir, "tinyshakespeare.txt")
    if not os.path.exists(out_path):
        print("Downloading tinyshakespeare...")
        r = requests.get(url)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(r.text)
    return out_path

def load_shakespeare(data_dir="./data"):
    """加载文本内容"""
    path = download_shakespeare(data_dir)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.stoi = {ch:i for i, ch in enumerate(chars)}
        self.itos = {i:ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)
    def encode(self, s):
        return [self.stoi[c] for c in s]
    def decode(self, idxs):
        return "".join([self.itos[i] for i in idxs])

def partition_text_for_workers(text, K=4, val_frac=0.1, ifshuffle=False, random_state=42):
    """
    - 切分文本为train/val
    - train再均分为K个worker子集
    """
    np.random.seed(random_state)
    N = len(text)
    val_size = int(N * val_frac)
    
    # 乱序切分开关
    if ifshuffle == False:
        train_size = N - val_size
        train_indices = np.arange(0, train_size)
        val_indices = np.arange(train_size, N)
        worker_splits = np.array_split(train_indices, K)
        workers_subsets = [split for split in worker_splits]
    else:
        idxs = np.arange(N)
        np.random.shuffle(idxs)

        val_indices = idxs[:val_size]
        train_indices = idxs[val_size:]

        # worker分段（长度尽量均等）
        worker_splits = np.array_split(train_indices, K)
        workers_subsets = [split for split in worker_splits]

    return workers_subsets, val_indices

class CharDataset(torch.utils.data.Dataset):
    """GPT输入格式：[B, T]，target右移一位"""
    def __init__(self, text, indices, tokenizer, block_size):
        self.tokenizer = tokenizer
        self.block_size = block_size
        # 将文本转为token id数组
        full_ids = np.array(tokenizer.encode(text), dtype=np.int64)
        self.data = full_ids[indices]
    def __len__(self):
        return len(self.data) - self.block_size
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.block_size]
        y = self.data[idx+1:idx+self.block_size+1]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def get_worker_dataloader_shakespeare(text, indices, tokenizer, block_size, batch_size=32, shuffle=True, drop_last=True):
    dataset = CharDataset(text, indices, tokenizer, block_size)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)

def get_validation_dataloader_shakespeare(text, val_indices, tokenizer, block_size, batch_size=64):
    dataset = CharDataset(text, val_indices, tokenizer, block_size)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
