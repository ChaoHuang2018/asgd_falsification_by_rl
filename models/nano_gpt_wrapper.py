import torch
import torch.nn as nn
import copy
from models.model import GPT, GPTConfig

class NanoGPTWrapper(nn.Module):
    def __init__(self, 
                 vocab_size=65, 
                 block_size=64, 
                 n_layer=2, 
                 n_head=2, 
                 n_embd=64, 
                 dropout=0.1,
                 bias=True,
                 device='cuda',
                 lr=0.001,               # 新增lr参数，建议与官方对齐
                 weight_decay=0.1,       # 新增weight_decay参数
                 betas=(0.9,0.99),       # 与官方一致
                 eps=1e-8):
        super().__init__()
        self.config = GPTConfig(
            vocab_size=vocab_size,
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            dropout=dropout,
            bias=bias,
        )
        self.device = device
        self.model = GPT(self.config).to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        # AdamW优化器，与nanoGPT完全一致 
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            eps=eps
        )
        
    def forward(self, idx, targets=None):
        return self.model(idx, targets)
    
    def clone(self):
        return copy.deepcopy(self)

    def get_params_vector(self):
        # 展开为单个向量，方便历史记录
        return torch.cat([p.data.view(-1) for p in self.parameters()])

    def set_params_vector(self, vec):
        # vec: 单向量 -> 参数重置
        pointer = 0
        for param in self.parameters():
            num = param.numel()
            param.data.copy_(vec[pointer:pointer+num].view_as(param))
            pointer += num

    # 不再使用手动梯度，使用AdamW处理
    def apply_grad(self, grad_vec, lr):
        # 按向量梯度手动SGD
        pointer = 0
        for param in self.parameters():
            num = param.numel()
            grad = grad_vec[pointer:pointer+num].view_as(param)
            param.data -= lr * grad
            pointer += num

    def compute_grad_and_loss(self, batch_idx, batch_targets, loss_fn=None):
        # batch_idx, batch_targets: [B, T]
        self.zero_grad()
        logits, loss = self.model(batch_idx, batch_targets)
        if loss_fn is not None:
            loss = loss_fn(logits.view(-1, logits.size(-1)), batch_targets.view(-1))
        loss.backward()
        # clip梯度防止爆炸
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
        grad_list = [p.grad.detach().clone().view(-1) for p in self.parameters()]
        grad_vec = torch.cat(grad_list)
        return grad_vec, loss.item()

    def set_weights_from(self, other):
        self.load_state_dict(other.state_dict())

    def get_param_norm(self, p=2):
        return torch.norm(self.get_params_vector(), p=p).item()

    def get_grad_norm(self, p=2):
        grads = []
        for param in self.parameters():
            if param.grad is not None:
                grads.append(param.grad.view(-1))
        if grads:
            grad_vec = torch.cat(grads)
            return torch.norm(grad_vec, p=p).item()
        else:
            return 0.0
    
    def step_optimizer(self):
        self.optimizer.step()
