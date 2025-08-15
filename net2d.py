# net2d.py
# --------------------------------------------
# 2D CNN (PyTorch) for Ariel ADC 2025
# 输入: map2d ∈ R^{B, 1, 40, 283}  —— AIRS 2D切片，已做星光谱归一化 & 整块去均值
# 目标: y_shift ∈ R^{B, 283}       —— 去均值后的光谱（均值≈0）
# 规范化: 训练阶段用 train 统计量做 [-1,1] 归一化：
#        map2d / data_abs_max,  y_shift / targets_abs_max
# 输出: Δ̂ ∈ R^{B, 283}（线性）
# 不确定度: 用 MC-Dropout 多次前向（保持 model.train()）估计均值与方差
# --------------------------------------------
from typing import Tuple
import torch
import torch.nn as nn
import numpy as np


def _same_pad_3x1()->Tuple[int, int]:
    """
    返回 3x1 卷积的 padding='same'
    """
    return (1,0)

def _same_pad_1x3()->Tuple[int, int]:
    """
    返回 1x3 卷积的 padding='same'
    """
    return (0,1)

# 2D-CNN（预测去均值的 283 维形状 Δ̂）
# 简单复刻 Keras 的拓扑（时向和波向交替卷积/池化）。用动态推断 Flatten 维度，不纠结手算。

class Net2D(nn.Module):
    """
    2D CNN（贴近原作者 Keras 拓扑，语义化命名 + 动态展平）
    Parameters
    ----------
    time_len : int
        输入的时间维长度（默认 40，对应固定窗口 75~115）
    wave_len : int
        输入的波长维长度（默认 283，对应 39..321）
    dropout : float
        全连接头部的 dropout 概率
    Forward
    -------
    x : torch.Tensor, shape (B, 1, time_len, wave_len)
        2D 观测（map2d），训练时请先做全局 [-1,1] 规范化：x /= data_abs_max
    Returns
    -------
    torch.Tensor, shape (B, wave_len)
        预测的 Δ̂（零均值的光谱形状）
    """
    def __init__(self,time_len:int=40,wave_len:int=283,dropout:float=0.2):
        super().__init__()
        self.time_len = time_len
        self.wave_len = wave_len

        # 时向卷积块（与原作者的(3,1)卷积一致）
        self.block_t1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 1), padding=_same_pad_3x1()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)), # 时间维/2
            nn.BatchNorm2d(32)
        )
        self.block_t2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 1), padding=_same_pad_3x1()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.block_t3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 1), padding=_same_pad_3x1()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.block_t4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=(3,1), padding=_same_pad_3x1()),
            nn.ReLU(),
        )

        # 波向卷积块（与原作者的(1,3)卷积一致）
        self.block_w1 = nn.Sequential(
            nn.Conv2d(256, 32, kernel_size=(1,3), padding=_same_pad_1x3()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1,2)), # 波长维/2
            nn.BatchNorm2d(32)
        )
        self.block_w2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 3), padding=_same_pad_1x3()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )
        self.block_w3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 3), padding=_same_pad_1x3()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )
        self.block_w4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=(1, 3), padding=_same_pad_1x3()),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)),
        )

        # 动态推断展平维度，避免Linear维度不匹配
        with torch.no_grad():
            dummy = torch.zeros(1,1,time_len,wave_len)
            z = self._forward_features(dummy)
            self.flat_dim = z.numel()

        # 全连接头（与原作者700-》283对齐）
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(700), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(700, wave_len),
        )

    def _forward_features(self, x: torch.Tensor)->torch.Tensor:
        """仅做卷积与池化，返回 (B, C, T', W')。"""
        z = self.block_t1(x)  # (B, 32, 20, 283)
        z = self.block_t2(z)  # (B, 64, 10, 283)
        z = self.block_t3(z)  # (B,128,  5, 283)
        z = self.block_t4(z)  # (B,256,  5, 283)
        z = self.block_w1(z)  # (B, 32,  5, ~141)
        z = self.block_w2(z)  # (B, 64,  5, ~70)
        z = self.block_w3(z)  # (B,128,  5, ~35)
        z = self.block_w4(z)  # (B,256,  5, ~17)
        return z

    def forward(self, x:torch.Tensor)->torch.Tensor:
        """
            Parameters
            ----------
                x : torch.Tensor, shape (B, 1, time_len, wave_len)
                    训练阶段请先做：x = x / data_abs_max
            Returns
            -------
                torch.Tensor, shape (B, wave_len)
                    预测 Δ̂
        """
        z = self._forward_features(x)
        y_hat = self.head(z) # (B, 283)
        return y_hat

# ---------------------------
# 训练 / 评估 / MC Dropout API
# ---------------------------

def train_2d_epoch(
        model:nn.Module, dataloader:torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        device:torch.device,
        data_abs_max:float,
        targets_abs_max:float,
)->float:
    """
        训练单个 epoch（MSE 对 y_shift）
        Parameters
        ----------
        model : Net2D（已 to(device)）
        dataloader : 产出 dict，包括 "map2d", "y_shift"
            - batch["map2d"] : (B,1,40,283)
            - batch["y_shift"]: (B,283)
        optimizer : torch optimizer
        device : torch.device
        data_abs_max : float
            训练集上 map2d 的绝对最大值（全局），用于 map2d 归一化
        targets_abs_max : float
            训练集上 y_shift 的绝对最大值（全局），用于 y_shift 归一化
        Returns
        -------
        float : epoch 平均损失（MSE）
    """
    model.train()
    mse = nn.MSELoss()
    running = 0.0

    for batch in dataloader:
        # [-1,1] 归一化（按训练集统计量）
        x = (batch["map2d"]/(data_abs_max+1e-12)).to(device, non_blocking=True) # (B,1,40,283)
        y = (batch["y_shift"]/(targets_abs_max+1e-12)).to(device, non_blocking=True) # (B,283)

        optimizer.zero_grad(set_to_none=True)
        y_hat = model(x)
        loss = mse(y_hat,y)
        loss.backward()
        optimizer.step()
        running += loss.item() * x.size(0)

    return running/len(dataloader.dataset)

@torch.no_grad()
def eval_2d_rmse(
        model:nn.Module,
        dataloader:torch.utils.data.DataLoader,
        device:torch.device,
        data_abs_max:float,
        targets_abs_max:float,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
        评估 RMSE（反归一化后，以物理尺度）
        Returns
        -------
        rmse : float
            预测 Δ̂ 与真值 Δ 的 RMSE
        preds : np.ndarray, shape (N, 283)
            反归一化后的预测
        trues : np.ndarray, shape (N, 283)
            真值（未归一化）
    """
    model.eval()
    preds, trues = [], []
    for batch in dataloader:
        x = (batch["map2d"]/(data_abs_max+1e-12)).to(device)
        y = batch["y_shift"].to(device)
        y_hat = model(x).cpu().numpy() * (targets_abs_max+1e-12) # 反归一化
        preds.append(y_hat)
        trues.append(y.cpu().numpy())

    preds = np.concatenate(preds, axis=0) # (N,283)
    trues = np.concatenate(trues, axis=0) # (N,283)
    rmse = float(((preds-trues)**2).mean()**0.5)

    return rmse, preds, trues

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
def mc_2d_on_loader(
        model:nn.Module,
        dataloader:torch.utils.data.DataLoader,
        device:torch.device,
        n_samples:int,
        data_abs_max:float,
        targets_abs_max:float,
):
    """
        MC Dropout：重复前向 n 次（保持 model.train() 使 Dropout 生效）估计 (μ, σ)
        Returns
        -------
        mu : np.ndarray, shape (N,283)
            预测均值（反归一化）
        sig: np.ndarray, shape (N,283)
            预测标准差（反归一化）
        y_true : np.ndarray, shape (N,283)
            真值（未归一化）
    """
    model.eval()
    enable_dropout_only(model)
    mu_list, sig_list, y_true = [],[],[]

    for batch in dataloader:
        x = (batch["map2d"]/(data_abs_max+1e-12)).to(device)
        y = batch["y_shift"].to(device)

        samples = []
        for _ in range(n_samples):
            samples.append(model(x).cpu().numpy()) #(B,283)
        samples =  np.stack(samples,axis=0) # (S,B,283)

        mu = samples.mean(axis=0)*(targets_abs_max+1e-12)
        sig = samples.std(axis=0)*(targets_abs_max+1e-12)

        mu_list.append(mu)
        sig_list.append(sig)
        y_true.append(y.cpu().numpy())

    mu = np.concatenate(mu_list,axis=0)
    sig = np.concatenate(sig_list,axis=0)
    y_true = np.concatenate(y_true,axis=0)
    return mu, sig, y_true