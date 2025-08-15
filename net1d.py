"""
One-Dimensional CNN for Ariel ADC 2025 (PyTorch, aligned with starter Keras)
============================================================================

输入  : 归一化白光曲线 wc — 形状 **(batch, 1, 187)**
         （仅 AIRS 构造：sum_λ / mean_all；不做 per-sample min-max。
          训练阶段用“训练集全局 min/max”统一缩放）
输出  : 光谱均值 μ̂ — 形状 **(batch, 1)**

MC Dropout : 在推理阶段保持 model.train()，多次前向取均值/方差。
"""

# from __future__ import annotations
from typing import Tuple
import torch
from torch import nn

# 模型本体
class Net1D(nn.Module):
    """
    Simple 1-D CNN aligned with the starter Keras model.

    Parameters
    ----------
    dropout_rate : float
        Dropout 概率（默认 0.2）

    Forward
    -------
    x : torch.Tensor, shape (B, 1, 187)
        White-light curve（已在训练阶段做统一归一化）
    Returns
    -------
    torch.Tensor, shape (B, 1)
        Predicted mean transit depth (linear)
    Notes
    -----
    - Conv1d(kernel=3, padding=0, 'valid') + MaxPool1d(2) × 4
    - 长度演化：187→92→45→21→9
    - Flatten 维度 = 256 * 9 = 2304（与 Keras 对齐）
    - 在第一层池化后加 BatchNorm1d(32)
    """
    def __init__(self, dropout_rate:float=0.2)->None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3), nn.ReLU(), # 187->185
            nn.MaxPool1d(2), # 185->92
            nn.BatchNorm1d(32),

            nn.Conv1d(32, 64, 3), nn.ReLU(), # 92->90
            nn.MaxPool1d(2), # 90->45

            nn.Conv1d(64, 128, 3), nn.ReLU(), # 45->43
            nn.MaxPool1d(2), # 43->21

            nn.Conv1d(128, 256, 3), nn.ReLU(), # 21->`19
            nn.MaxPool1d(2), # 19->9
        )
        with torch.no_grad():
            L = self.features(torch.zeros(1,1,187)).shape[-1]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * L, 500), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(500, 100), nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(100, 1)  # 输出 μ̂
        )

    def forward(self, x:torch.Tensor)->torch.Tensor:
        """
        Forward pass.
            Parameters
                ----------
                x : torch.Tensor, shape (B, 1, 187)
                    Normalised white-light curve.
            Returns
                -------
                torch.Tensor, shape (B, 1)
                    Mean transit depth.
        """
        z = self.features(x)
        return self.head(z)

# Training / inference helpers
def train_1d_epoch(
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        optim: torch.optim.Optimizer,
        device:torch.device
)->float:
    """
        单个 epoch 训练函数。
        Parameters
        ----------
        model      : Net1D (already on device)
        dataloader : yields dict with keys "wc", "y_mean"
        optim      : torch optimizer
        device     : torch.device
        Returns
        -------
        float : epoch mean loss (MSE)
    """
    model.train()
    mse = nn.MSELoss()
    running = 0.0
    for batch in dataloader:
        # 注意：在 Notebook/主程序里，先对 batch["wc"] 做“训练集全局 min/max”的统一归一化
        x = batch["wc"].to(device, non_blocking=True) #(B,1,187)
        y = batch["y_mean"].to(device, non_blocking=True)#(B,1)
        optim.zero_grad()
        y_hat = model(x)
        loss = mse(y_hat, y)
        loss.backward()
        optim.step()
        running += loss.item() * x.size(0)
    return running / len(dataloader.dataset)

def enable_dropout_only(model:nn.Module)->None:
    """
        Keep model in eval() but force ONLY Dropout layers into train() so MC dropout works,
        while BatchNorm stays in eval() (frozen running stats).
    """
    for mod in model.modules():
        if isinstance(mod, (torch.nn.Dropout,torch.nn.AlphaDropout)):
            mod.train()
        elif isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.eval()

@torch.no_grad()
def predict_mc_dropout(
        model:nn.Module,
        x:torch.Tensor,
        n_samples:int=200,
)->Tuple[torch.Tensor, torch.Tensor]:
    """
        多次前向推理以估计 (μ̂, σ_μ̂)。
        Parameters
        ----------
        model      : Net1D (keep in *train* mode to enable Dropout)
        x          : torch.Tensor, shape (B, 1, 374)  — already on same device
        n_samples  : int, default 200， 采样次数
        Returns
        -------
        μ_hat : torch.Tensor, shape (B, 1)
        σ_hat : torch.Tensor, shape (B, 1)
    """
    model.eval()
    enable_dropout_only(model)

    preds = []
    for _ in range(n_samples):
        preds.append(model(x))
    preds = torch.stack(preds, dim=0)
    mu = preds.mean(dim=0)
    sig = preds.std(dim=0)
    return mu, sig

@torch.no_grad()
def mc_1d_on_loader(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    n_samples: int = 200,
):
    """
    返回:
      mu  : (N,)   —— 反归一化后的 y_mean 预测均值
      sig : (N,)   —— 反归一化后的 y_mean 预测标准差
      y   : (N,)   —— 真值（未归一化）
    依赖外部的 scale/unscale 函数: scale_wc_batch, unscale_y_batch 以及全局 ymin/ymax
    """
    model.eval()
    enable_dropout_only(model)

    mu_list, sig_list, y_true = [], [], []
    for batch in dataloader:
        x = scale_wc_batch(batch["wc"].to(device))          # (B,1,187) in [0,1]
        y = batch["y_mean"].to(device)                      # (B,1) original scale

        # 多次前向，收集在 CPU，避免显存积累
        outs = []
        for _ in range(n_samples):
            outs.append(model(x).detach().cpu())            # (B,1) in [0,1] scale
        outs = torch.stack(outs, dim=0)                     # (S,B,1)

        mu_norm = outs.mean(dim=0).squeeze(-1)              # (B,)
        sig_norm = outs.std(dim=0).squeeze(-1)              # (B,)

        # 反归一化：均值线性可直接整体反归一化；std 乘以尺度
        mu = unscale_y_batch(mu_norm.numpy().reshape(-1, 1)).squeeze(1)                 # (B,)
        sig = (sig_norm.numpy() * (ymax - ymin + 1e-8))                                   # (B,)

        mu_list.append(mu)
        sig_list.append(sig)
        y_true.append(y.cpu().numpy().squeeze(1))

    mu = np.concatenate(mu_list, axis=0)    # (N,)
    sig = np.concatenate(sig_list, axis=0)  # (N,)
    y  = np.concatenate(y_true, axis=0)     # (N,)
    return mu, sig, y