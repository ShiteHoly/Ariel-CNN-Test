import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import preprocess

AIR_SLICE = (39,321)
# WIN_FGS = (23500, 44000)
# WIN_AIRS = (1958, 3666)
# WIN_FGS_OOT = 200
# WIN_AIRS_OOT = 170
BIN_LEN = 187 #时间分箱长度（作者使用）
CUT_BEGIN, CUT_END = 75, 115 # in-transit固定窗口 (作者使用）

def resample_1d(arr:torch.Tensor, target_len: int=187)->torch.Tensor:
    """
        将 1D 序列按均匀分箱重采样到 target_len。
        Parameters
        ----------
        arr : torch.Tensor, shape (T,)
            原始时间序列（例如白光）
        target_len : int
            目标分箱长度（默认 187）
        Returns
        -------
        torch.Tensor, shape (target_len,)
            分箱平均后的 1D 序列
        """
    T= arr.shape[0]
    m = T//target_len
    if m < 1:
        raise ValueError(f"Cannot resample {T} to {target_len} (m={m})")
    trimmed = arr[:m*target_len].view(target_len,m).mean(dim=1)
    return trimmed

def resample_2d_time(mat:torch.Tensor, bins:int=BIN_LEN)->torch.Tensor:
    """
        将 2D 矩阵按“时间维”均匀分箱到 bins。
        Parameters
        ----------
        mat : torch.Tensor, shape (T, W)
            例如 AIRS 的 (time, wavelength) 图
        bins : int
            目标时间分箱长度（默认 187）
        Returns
        -------
        torch.Tensor, shape (bins, W)
            分箱平均后的 2D 矩阵
        """
    T,m = mat.shape[0],mat.shape[0]//bins
    trim = mat[:m*bins].view(bins,m,-1).mean(dim=1)
    return trim

# Dataset class for CNN model
class ArielCNNDataset(Dataset):
    """
    读取并处理单个行星的观测，构造 1D/2D CNN 需要的输入与标签。
    输出字段（keys 不变）：
    - pid   : str
    - wc (white-light curve)   : torch.float32, shape (1, 187)
              * 对齐原作者：仅用 AIRS 构造白光
              * 步骤：AIRS 沿 y 求和 → (T,356) → 切 39..321 → (T,283)
                      → time-binning 到 187 → (187,283)
                      → white_curve = sum_over_lambda / mean_over_all_pixels
              * 不在 Dataset 内做 per-sample min-max。训练阶段用“训练集全局 min/max”。
    - map2d : torch.float32, shape (1, 40, 283)
              * 对齐原作者：做星光谱归一化（头 50 + 尾 50 帧），
                切 in-transit 固定窗口 [75:115) 40 帧，
                对整块做“去均值”（减去一个标量），最后加通道维。
              * [-1,1] 的归一化也放在训练阶段（用训练集统计量）。
    - （仅 train 时）
      y_mean  : torch.float32, shape (1,)   —— 光谱均值（1D-CNN 目标）
      y_shift : torch.float32, shape (283,) —— 去均值后的光谱（2D-CNN 目标）
    Notes
    -----
    * 快路径（disk_cache_dir）期望缓存中的 wc 为形状 (1,187)，map2d 为 (1,40,283)。
      如果你还在用旧缓存（wc 是 (1,374)），会抛出明确的错误提示。
    """
    def __init__(self,base_dir,planet_ids=None,split="train",return_labels=True,cache_calib=True,disk_cache_dir=None):
        self.base_dir = base_dir
        self.split = split
        self.return_labels = return_labels and (split == "train")
        self.cache_calib = cache_calib
        self._calib_cache = {}
        self.disk_cache_dir = disk_cache_dir

        # planet list
        if planet_ids is None:
            split_dir = os.path.join(base_dir,split)
            planet_ids = sorted(d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir,d)))
        self.pids = planet_ids

        if self.return_labels:
            df = pd.read_csv(os.path.join(base_dir, "train.csv")).set_index("planet_id")
            df.index =df.index.map(str) #保证与目录名一致
            self._y_map = {str(idx):row.values.astype("float32") for idx, row in df.iterrows()}

    # # ---- 低级 I/O：读 parquet + 标定 → 返回已做 CDS 的张量 ----
    def _load_sensor(self, pid, band):
        """
                Parameters
                ----------
                pid : str
                band: str, in {"AIRS-CH0", "FGS1"}
                Returns
                -------
                torch.Tensor
                    AIRS : (5625, 32, 356)
                    FGS1 : (67500, 1024)
                """
        pdir = os.path.join(self.base_dir, self.split, pid)
        sig_path = os.path.join(pdir, f"{band}_signal_0.parquet")
        cal_dir = os.path.join(pdir, f"{band}_calibration_0")

        raw = preprocess.read_signal(sig_path)

        if self.cache_calib and (pid, band) in self._calib_cache:
            calib = self._calib_cache[(pid, band)]
        else:
            calib = preprocess.read_calibration(cal_dir)
            if self.cache_calib:
                self._calib_cache[(pid, band)] = calib

        processed_signal = preprocess.process_data(raw, calib)# AIRS:(5625,32,356) / FGS1:(67500,1024)
        return processed_signal

    def __len__(self): return len(self.pids)

    def __getitem__(self, idx):
        pid = self.pids[idx]

        # 加个快速通道：如果有缓存（from .npz cache)直接读并返回：
        if self.disk_cache_dir is not None:
            npz_path = os.path.join(self.disk_cache_dir, f"{pid}.npz")
            if os.path.exists(npz_path):
                z = np.load(npz_path)
                sample = {
                    "pid": pid,
                    "wc": torch.tensor(z["wc"], dtype=torch.float32),  # (1, 187)
                    "map2d": torch.tensor(z["map2d"], dtype=torch.float32),  # (1, 40, 283)
                }

                # 形状检查
                if sample["wc"].shape!= (1,187):
                    raise ValueError(
                        f"[Cache shape mismatch] wc shape {tuple(sample['wc'].shape)} != (1,187). "
                        f"请切换到新缓存目录（如 cnn_cache_wc187/train），或重建缓存。"
                    )
                if sample["map2d"].shape != (1, 40, 283):
                    raise ValueError(
                        f"[Cache shape mismatch] map2d shape {tuple(sample['map2d'].shape)} != (1,40,283)."
                    )

                if self.return_labels:
                    sample.update({
                        "y_mean": torch.tensor(z["y_mean"], dtype=torch.float32),  # (1,)
                        "y_shift": torch.tensor(z["y_shift"], dtype=torch.float32)  # (283,)
                    })
                return sample
        # 慢路径：现算
        # -----FGS 白光：像素和-》（67500，）暂时用不着，先封起来
        # fgs = self._load_sensor(pid, "FGS1") #(67500,1024)
        # fgs_white = fgs.sum(dim=1).cpu()# (67500,)

        # --- AIRS: 沿 y 求和 -> (T,356)，再切 39–321 -> (T,283)
        airs = self._load_sensor(pid,"AIRS-CH0") #(5625,32,356)
        airs_2d = airs.sum(dim=1)[:,AIR_SLICE[0]:AIR_SLICE[1]+1].cpu() # (5625,283)

        # === 1D-CNN 的 wc：对齐原作者（仅 AIRS，(1,187)） ===
        # time-binning 到 187 帧
        airs_2d_bin = resample_2d_time(airs_2d) # (187,283)
        # 按作者：white_curve = sum_over_lambda/mean_over_all_pixels
        wc_mean = airs_2d_bin.mean()
        wc_187 = airs_2d_bin.sum(dim=1)/ (wc_mean+1e-8) # (187,)
        wc = wc_187.unsqueeze(0) # (1,187)，不做min-max 归一化per sample

        # === 2D-CNN 的 map2d：星光谱归一化 → in-transit 切片 → 整块去均值 ===
        # 星光谱：头 50 + 尾 50 帧（对齐作者 norm_star_spectrum）
        oot_left = airs_2d_bin[:50].mean(dim=0) # (283,)
        oot_right = airs_2d_bin[-50:].mean(dim=0) # (283,)
        star_spec = oot_left + oot_right # (283,)
        airs_2d_norm = airs_2d_bin/(star_spec.clamp_min(1e-8)) # (187,283)
        # in-transit 固定窗口 [75:115) 40 帧
        map_slice = airs_2d_norm[CUT_BEGIN:CUT_END] # (40,283)
        # 整块去均值（减去一个标量）
        map_centered = map_slice - map_slice.mean() # (40,283)
        # 加通道维度，得到 (1,40,283)
        map2d = map_centered.unsqueeze(0) # (1,40,283)

        sample = {"pid":pid, "wc":wc, "map2d":map2d}

        if self.return_labels:
            y_full = torch.from_numpy(self._y_map[pid]) # (283,)
            y_mean = y_full.mean().unsqueeze(0) # (1,)
            sample.update({
                "y_mean": y_mean,
                "y_shift": y_full - y_mean,
            })

        return sample