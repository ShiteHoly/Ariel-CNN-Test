import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error
import torch

# ---Some tool functions---

def time_bin_1d(x: torch.Tensor, bins: int = 150) -> torch.Tensor:
    """
    将 1D 时间序列按时间均匀分箱并做平均池化（降采样）。
    Args:
        x (torch.Tensor): 形状 (T,) 的 1D 张量；类型建议为 torch.float32。
        bins (int, optional): 目标分箱数（降采样后的长度）。默认 150。
    Returns:
        torch.Tensor: 分箱后的 1D 张量。
            - 如果 T >= bins，则返回形状为 (bins,) 的张量。
            - 如果 T < bins，则直接返回原始 x（不做分箱）。
    Notes:
        - 实现为简单的整除截断：仅使用前 m*bins 个样本（m = T // bins），再对每个箱平均。
        - 不会改变数据类型与设备（device）；若要保证 CPU，请在外部调用 .cpu()。
    """
    T = x.shape[0]
    if T < bins:
        return x
    m = T // bins
    x = x[:m * bins].view(bins, m).mean(dim=1)
    return x


def smooth_moving_average(x: np.darray, k: int = 51) -> np.ndarray:
    """
    对 1D numpy 数组做简易滑动平均平滑。
    Args:
        x (np.ndarray): 形状 (L,) 的 1D 数组，dtype 任意可数值类型。
        k (int, optional): 窗口长度；建议为奇数（对称）。默认 51。
    Returns:
        np.ndarray: 与 x 等长的平滑后 1D 数组（float64）。
    Notes:
        - 如 k < 3 则直接返回原始 x。
        - 若 k 为偶数，会自动 +1 变为奇数。
        - 使用 np.convolve(mode="same")，边界采用零填充的卷积行为。
    """
    if k < 3:
        return x
    if k % 2 == 0:
        k += 1  # 确保 k 为奇数
    ker = np.ones(k, dtype=np.float64) / k
    return np.convolve(x.astype(np.float64), ker, mode="same")


def find_transit_center_from_white(white_1d: torch.Tensor, bins: int = 150, smooth_k: int = 51) -> int:
    """
    基于白光曲线自动估计凌日中心帧索引（在“分箱后”的时间轴上）。
    Args:
        white_1d (torch.Tensor): 白光曲线，形状 (T,)，torch.float。
        bins (int, optional): time_bin_1d 的目标长度。默认 150。
        smooth_k (int, optional): 平滑窗口长度（奇数最佳）。默认 51。
    Returns:
        int: 凌日中心在“分箱后序列”中的索引（范围 [0, bins-1] 或 [0, len(x_binned)-1]）。
    Notes:
        - 流程：先用 time_bin_1d 降采样 → 转 numpy → smooth_moving_average 平滑 → 取全局最小值索引。
        - 若白光没有明显凹谷，该方法仍返回某个最小点；可在外层加阈值过滤。
    """
    # 感觉不靠谱
    x_binned = time_bin_1d(white_1d, bins=bins)
    xn = x_binned.cpu().numpy().astype(np.float64)
    xs = smooth_moving_average(xn, k=smooth_k)
    return int(np.argmin(xs))


def rel_drop(white_1d_binned: torch.Tensor, center_idx: int, in_width: int = 40, oot_border: int = 20) -> float:
    """
    计算“相对下降幅度”特征：(OOT_mean - IN_mean) / max(OOT_mean, eps)。
    Args:
        white_1d_binned (torch.Tensor): 已分箱的白光曲线，形状 (B,)，B≈bins。
        center_idx (int): 凌日中心（在分箱后的索引）。
        in_width (int, optional): 入凌窗口宽度（帧数，分箱后单位）。默认 40。
        oot_border (int, optional): OOT 采用首尾各多少帧。默认 20。
    Returns:
        float: 相对下降幅度特征（标量）。
    Notes:
        - 入凌窗口 = [center_idx - in_width/2, center_idx + in_width/2] 与边界裁剪。
        - OOT = 序列首部的前 oot_border 帧 + 尾部的后 oot_border 帧。
        - 若 OOT 或 IN 为空片段，会引发 RuntimeError；请在外部确保 bins / 参数合理。
    """
    x = white_1d_binned
    B = x.shape[0]
    half = in_width // 2
    s = max(0, center_idx - half)
    e = min(B, center_idx + half)
    if s >= e:
        raise RuntimeError(f"Invalid IN segment: start {s}, end {e}, bins {B}, in_width {in_width}")

    in_mean = x[s:e].mean().item()

    if oot_border <= 0 or 2 * oot_border > B:
        raise RuntimeError(f"Invalid OOT segment: oot_border {oot_border}, bins {B}")

    left = x[:oot_border]
    right = x[-oot_border:]
    oot = torch.cat([left, right], dim=0)
    oot_mean = oot.mean().item()

    return float((oot_mean - in_mean) / max(oot_mean, 1e-6))


def build_ridge_features_from_sample(sample: dict, bins: int = 150, in_width: int = 40,
                                     oot_border: int = 20) -> np.ndarray:
    """
    从一个样本（Dataset 返回的字典）构造岭回归的 2 维特征。
    Args:
        sample (dict): 由 Dataset.__getitem__ 返回的样本，包含：
            - "fgs_white": torch.Tensor, 形状 (T_fgs,)
            - "airs_2d"  : torch.Tensor, 形状 (T_airs, 283) —— 已沿 y 求和并切片到 39–321
        bins (int, optional): 分箱长度（用于白光自适应中心估计与 OOT/IN 平均）。默认 150。
        in_width (int, optional): 入凌窗口宽度（分箱后帧数）。默认 40。
        oot_border (int, optional): OOT 边界帧数。默认 20。
    Returns:
        np.ndarray: 形状 (2,) 的 float32 数组：
            [ rel_drop_fgs, rel_drop_airs ]，分别来自 FGS 白光与 AIRS 白光。
    Raises:
        RuntimeError: 当 in_window / oot_border 配置导致空片段时抛出。
    Notes:
        - AIRS 白光 = 对 (time, 283) 沿波长求均值得到 (time,)。
        - 凌日中心分别在 FGS 白光与 AIRS 白光上独立估计（鲁棒性更好）。
    """
    # FGS
    fgs_white = sample["fgs_white"]  # (T_fgs,
    fgs_binned = time_bin_1d(fgs_white, bins=bins)
    c_fgs = find_transit_center_from_white(fgs_white, bins=bins, smooth_k=51)
    feat_fgs = rel_drop(fgs_binned, c_fgs, in_width=in_width, oot_border=oot_border)
    # AIRS
    airs_2d = sample["airs_2d"]  # (T_airs, 283)
    airs_white = airs_2d.mean(dim=1)  # (T_airs,)
    airs_binned = time_bin_1d(airs_white, bins=bins)
    c_airs = find_transit_center_from_white(airs_white, bins=bins, smooth_k=51)
    feat_airs = rel_drop(airs_binned, c_airs, in_width=in_width, oot_border=oot_border)

    return np.array([feat_fgs, feat_airs], dtype=np.float32)  # (2,)


def build_XY_from_dataset(ds: Dataset, bins: int = 150, in_width: int = 40, oot_border: int = 20,
                          with_labels: bool = True):
    """
    将带标签的 Dataset（或测试集 Dataset）迭代为 sklearn 可用的 (X, Y, pids)。
    Args:
        ds (torch.utils.data.Dataset): 你的 ArielSignalDataset 实例。
        bins (int, optional): 见 build_ridge_features_from_sample。默认 150。
        in_width (int, optional): 见 build_ridge_features_from_sample。默认 40。
        oot_border (int, optional): 见 build_ridge_features_from_sample。默认 20。
        with_labels (bool, optional): 是否同时收集标签 Y（训练/验证集）。默认 True。
    Returns:
        tuple:
            - X (np.ndarray): 形状 (N, 2)，岭回归输入特征。
            - Y (np.ndarray or None): 若 with_labels=True，则 (N, 283)；否则为 None。
            - pids (np.ndarray): 形状 (N,)，对应每个样本的 planet_id（int）。
    Raises:
        KeyError: 当 with_labels=True 且样本不包含 "y" 键时抛出。
    Notes:
        - 直接迭代 Dataset，避免 DataLoader 的打乱；确保 X 与 Y 的顺序一一对应。
        - 若数据量很大，也可以分块构建再 np.concatenate，但 Ridge 通常一次性 fit。
    """
    X_list, Y_list, pid_list = [], [], []
    for i in range(len(ds)):
        sample = ds[i]
        X_list.append(
            build_ridge_features_from_sample(sample, bins=bins, in_width=in_width, oot_border=oot_border))  # (2,)
        pid_list.append(sample["planet_id"])
        if with_labels:
            if "y" not in sample:
                raise KeyError(f"Sample {i} does not contain 'y' key for labels.")
            Y_list.append(sample["y"].numpy())  # (283,)

    X = np.stack(X_list, axis=0)
    pids = np.array(pid_list)
    Y = np.stack(Y_list, axis=0) if (with_labels and len(Y_list) > 0) else None
    return X, Y, pids  # X: (N, 2), Y: (N, 283) or None, pids: (N,)


def ridge_oof_and_fit(X: np.ndarray, Y: np.ndarray, alpha: float = 1e-12, n_splits: int = 5, random_state: int = 42):
    """
    使用 KFold 做岭回归的 OOF 预测与评估，并在全训练集上拟合最终模型。
    Args:
        X (np.ndarray): 形状 (N, 2) 的特征矩阵（两维特征）。
        Y (np.ndarray): 形状 (N, 283) 的目标矩阵（每个样本 283 维光谱）。
        alpha (float, optional): Ridge 的正则化强度。默认 1e-12（非常弱）。
        n_splits (int, optional): KFold 折数。默认 5。
        random_state (int, optional): 随机种子（用于 KFold shuffle）。默认 42。
    Returns:
        dict: 包含以下键的字典：
            - "estimator": 在全训练集上拟合完成的 Ridge 实例。
            - "Y_oof": 形状 (N, 283) 的 OOF 预测。
            - "rmse": 标量，OOF 全局 RMSE。
            - "rmse_per_wl": 形状 (283,) 的逐波长 RMSE。
    Raises:
        ValueError: 若 X 或 Y 形状不符合要求时抛出。
    Notes:
        - 使用 sklearn.cross_val_predict 得到 OOF 预测（多输出回归兼容）。
        - 返回的 estimator 可直接用于 test 预测；rmse 可作为统一 sigma。
    """
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"X must be 2D with shape (N, 2), got {X.shape}")
    if Y.ndim != 2 or Y.shape[1] != 283:
        raise ValueError(f"Y must be 2D with shape (N, 283), got {Y.shape}")

    ridge = Ridge(alpha=alpha, random_state=random_state)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    Y_oof = cross_val_predict(ridge, X, Y, cv=kf, n_jobs=-1)
    rmse = float(np.sqrt(mean_squared_error(Y, Y_oof)))
    rmse_per_wl = np.sqrt(np.mean((Y - Y_oof) ** 2, axis=0)).mean(axis=0)

    ridge.fit(X, Y)
    return {
        "estimator": ridge,
        "Y_oof": Y_oof,
        "rmse": rmse,
        "rmse_per_wl": rmse_per_wl
    }


def ridge_predict_with_sigma(estimator: Ridge, X_test: np.ndarray, sigma_global: float = None,
                             sigma_per_wl: np.array = None):
    """
    用已训练好的 Ridge 做预测，并组装 sigma（不确定度）。
    Args:
        estimator (sklearn.linear_model.Ridge): 已在全训练集上拟合完成的模型。
        X_test (np.ndarray): 形状 (N_test, 2) 的测试特征。
        sigma_global (float, optional): 全局 RMSE（标量），将广播为 (N_test, 283)。
        sigma_per_wl (np.ndarray, optional): 形状 (283,) 的逐波长 RMSE。
    Returns:
        tuple:
            - Y_pred (np.ndarray): 形状 (N_test, 283) 的均值预测。
            - Sigma (np.ndarray): 形状 (N_test, 283) 的不确定度（优先使用 sigma_per_wl，否则用 sigma_global）。
    Raises:
        ValueError: 当既未提供 sigma_global 也未提供 sigma_per_wl 时抛出。
    Notes:
        - 比赛提交通常需要 mean 和 sigma 两部分；若你有更好的 sigma 估计方式，可替换本函数。
    """
    Y_pred = estimator.predict(X_test)
    if sigma_per_wl is not None:
        Sigma = np.broadcast_to(sigma_per_wl.reshape(1, -1), Y_pred.shape).copy()
    elif sigma_global is not None:
        Sigma = np.full_like(Y_pred, fill_value=float(sigma_global))
    else:
        raise ValueError("Either sigma_global or sigma_per_wl must be provided.")
    return Y_pred, Sigma