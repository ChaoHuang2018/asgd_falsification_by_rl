import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class SimpleCNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))      # [B,32,32,32]
        x = self.pool(F.relu(self.conv2(x)))  # [B,64,16,16]
        x = F.relu(self.conv3(x))      # [B,128,16,16]
        x = self.pool(F.relu(self.conv4(x)))  # [B,256,8,8]
        # x = F.adaptive_avg_pool2d(x, (2,2))  # [B,256,2,2]
        k = x.shape[-1] // 2                       # 8//2=4（核=步长=4）
        x = F.avg_pool2d(x, kernel_size=k, stride=k)  # [B,256,2,2]，确定性

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def clone(self):
        # 返回模型的深拷贝（用于worker副本/快照）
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

    def apply_grad(self, grad_vec, lr):
        # 按向量梯度手动SGD
        pointer = 0
        for param in self.parameters():
            num = param.numel()
            grad = grad_vec[pointer:pointer+num].view_as(param)
            param.data -= lr * grad
            pointer += num

    def compute_grad_and_loss(self, batch_x, batch_y, loss_fn=nn.CrossEntropyLoss()):
        # 一步forward+backward，返回梯度和loss
        self.zero_grad()
        logits = self.forward(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        # clip梯度，防止爆炸
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10)
        grad_list = [p.grad.detach().clone().view(-1) for p in self.parameters()]
        grad_vec = torch.cat(grad_list)
        return grad_vec, loss.item()

    def set_weights_from(self, other):
        # 用于全局参数同步
        self.load_state_dict(other.state_dict())

    def get_param_norm(self, p=2):
        # 返回所有参数的p范数
        return torch.norm(self.get_params_vector(), p=p).item()

    def get_grad_norm(self, p=2):
        grads = []
        for p in self.parameters():
            if p.grad is not None:
                grads.append(p.grad.view(-1))
        if grads:
            grad_vec = torch.cat(grads)
            return torch.norm(grad_vec, p=p).item()
        else:
            return 0.0