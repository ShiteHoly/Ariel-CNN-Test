import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dotenv
import torch
import pyarrow.parquet as pq
import torch.nn.functional as F

dotenv.load_dotenv()
base_url = os.getenv("BASE_URL", "/kaggle/input/ariel-data-challenge-2025")

def show_figure(array, title=None, cmap="gray", aspect="auto"):
    image = array
    plt.figure(figsize=(8, 4))
    plt.imshow(image, cmap=cmap, aspect=aspect, vmin=-840, vmax=-660)
    if title:
        plt.title(title)
    plt.xlabel("Spectral direction — 356 px")
    plt.ylabel("Spatial direction — 32 px")
    plt.colorbar(label="Counts")
    plt.tight_layout()
    plt.show()


def reverse_adc(raw_signal: torch.Tensor):
    # NOTE: You will need to define AIRS_gain and AIRS_offset
    # For this competition, they are the same for all planets:
    AIRS_gain = 0.4369
    AIRS_offset = -1000.0
    return raw_signal / AIRS_gain + AIRS_offset  # Use division for reversal


def subtract_dark(raw_signal: torch.Tensor, dark_frame: torch.Tensor):
    """
    Subtract the dark frame from the raw signal.
    """
    # CORRECTED: Use a relative path to read axis_info
    axis_info_path = os.path.join(base_url, "axis_info.parquet")
    dt = pq.read_table(axis_info_path)["AIRS-CH0-integration_time"].drop_null().to_numpy().copy()

    # This logic for alternating integration times is specific to the competition
    dt[1::2] += 0.1

    dt = torch.tensor(dt, dtype=torch.float32, device="cuda")
    dt = dt.view(-1, 1, 1)
    return raw_signal - dark_frame * dt


def fix_dead_pixels_vectorized(signal, dead_pixels):
    """
    使用高效的卷积操作替换坏点。

    Args:
        signal (torch.Tensor): 输入信号，形状为 (B, H, W)，例如 (1250, 32, 356)。
        dead_pixels (torch.Tensor): 坏点掩码，形状为 (H, W)，例如 (32, 356)。

    Returns:
        torch.Tensor: 修复后的信号，形状与输入相同。
    """
    # 确保输入是 PyTorch Tensors
    # if not isinstance(signal, torch.Tensor):
    #     signal = torch.tensor(signal, dtype=torch.float32)
    # if not isinstance(dead_pixels, torch.Tensor):
    #     dead_pixels = torch.tensor(dead_pixels, dtype=torch.float32)

    # --- 1. 准备卷积 ---
    # a. 将2D掩码转换为布尔型，并适配3D信号的形状
    # mask 形状: (32, 356) -> (1, 32, 356)，以便广播到 (1250, 32, 356)
    mask = (dead_pixels == 1).unsqueeze(0)

    # b. 创建一个3x3的求和卷积核
    # conv2d需要4D输入: (out_channels, in_channels, kH, kW)
    kernel = torch.ones((1, 1, 3, 3), device=signal.device, dtype=signal.dtype)

    # c. 信号需要是4D: (B, C, H, W)。我们的信号是(B, H, W)，所以增加一个channel维度
    # signal_4d 形状: (1250, 32, 356) -> (1250, 1, 32, 356)
    signal_4d = signal.unsqueeze(1)

    # # --- 2. 计算邻居像素的和 ---
    # # 使用反射填充，与你原始代码的意图一致
    # # padding=1确保卷积后尺寸不变
    # sum_of_9_pixels = F.conv2d(signal_4d, kernel, padding='same', padding_mode='reflect')

    # --- 2. 【核心修正】分开执行填充和卷积 ---

    # 步骤 2a: 手动进行 'reflect' 填充
    # 我们需要在最后两个维度（H和W）的上下左右各填充1个像素
    # pad元组格式: (pad_left, pad_right, pad_top, pad_bottom)
    padded_signal_4d = F.pad(signal_4d, (1, 1, 1, 1), mode='reflect')

    # 步骤 2b: 在已填充的张量上执行卷积，此时 padding 设置为 0 或 'valid'
    # 'valid' 意味着不进行任何填充，这正是我们现在需要的
    sum_of_9_pixels = F.conv2d(padded_signal_4d, kernel, padding='valid')

    # ----------------------------------------------

    # 从4D转回3D，方便后续计算
    sum_of_9_pixels = sum_of_9_pixels.squeeze(1)

    # --- 3. 计算邻居像素的均值 ---
    # 9个像素的和 - 中心像素 = 8个邻居的和
    sum_of_8_neighbors = sum_of_9_pixels - signal
    mean_of_8_neighbors = sum_of_8_neighbors / 8.0

    # --- 4. 使用掩码替换坏点 ---
    # torch.where是最高效、最清晰的条件替换方法
    # torch.where(condition, value_if_true, value_if_false)
    # mask会被自动广播到signal的形状
    fixed_signal = torch.where(mask, mean_of_8_neighbors, signal)

    return fixed_signal


def linearity_correction(signal, linear_corr):
    """
    Perform linearity correction on the signal using polynomial coefficients and Horner's Method.
    """
    # Reshape linear_corr to match the signal shape and use Horner's method
    # Your implementation is good, but the one from the high-perf script is standard:
    c = linear_corr.view(6, signal.shape[1], signal.shape[2])  # Ensure correct shape

    # Using horner's method to evaluate the polynomial
    return ((((c[5] * signal + c[4]) * signal + c[3]) * signal + c[2]) * signal + c[1]) * signal + c[0]


# --- NEW: Add the CDS function ---
def get_cds(signal: torch.Tensor):
    """
    Step 5: Get Correlated Double Sampling (CDS)
    The science frames are alternating between the start of the exposure and the end of
    the exposure. The final CDS is the difference (End of exposure) - (Start of exposure).
    """
    if signal.ndim == 3:
        return signal[1::2, :, :] - signal[::2, :, :]
    else:
        return signal[1::2,:] - signal[::2,:]


def flat_correction(signal, flat_frame):
    """
    Perform flat field correction on the signal using the flat frame.
    """
    # Normalize the flat frame
    # A small epsilon is added to prevent division by zero
    epsilon = 1e-8
    normalized_flat = flat_frame / (torch.mean(flat_frame) + epsilon)

    # Apply flat field correction
    corrected_signal = signal / normalized_flat
    return corrected_signal


# --- REORDERED & UNCOMMENTED: The main processing pipeline ---
def process_data(raw_signal, calibration_data):
    """
    Process the raw signal with the complete calibration pipeline.
    """
    # Step 1: Reverse ADC
    if raw_signal.ndim == 3:  # For AIRS-CH0
        processed_signal = reverse_adc(raw_signal)

        # Step 2: Substitute dead pixels
        # Consider replacing with NaN masking for better results before interpolation
        dead_pixels = calibration_data['dead']
        processed_signal = fix_dead_pixels_vectorized(processed_signal, dead_pixels)

        # Step 3: Perform linearity correction
        linear_corr = calibration_data['linear_corr']
        processed_signal = linearity_correction(processed_signal, linear_corr)

        # Step 4: Subtract dark frame
        dark_frame = calibration_data['dark']
        processed_signal = subtract_dark(processed_signal, dark_frame)

        # Step 5: Get Correlated Double Sampling (CDS) - THE NEW STEP
        processed_signal = get_cds(processed_signal)

        # Step 6: Perform flat field correction
        flat_frame = calibration_data['flat']
        processed_signal = flat_correction(processed_signal, flat_frame)

        return processed_signal

    else:
        processed_signal = reverse_adc(raw_signal)
        # processed_signal = fix_dead_pixels_vectorized(processed_signal, dead_pixels)
        # processed_signal = linearity_correction(processed_signal, calibration_data['linear_corr'])
        # processed_signal = subtract_dark(processed_signal, calibration_data['dark'])
        # processed_signal = flat_correction(processed_signal, calibration_data['flat'])
        processed_signal = get_cds(processed_signal)
        return processed_signal

def read_signal(path):
    """
    Read data from a parquet file and return a PyTorch tensor.
    """
    # Read the parquet file using PyArrow
    arrow_table = pq.read_table(path)

    # Convert to Pandas DataFrame and then to NumPy array
    numpy_array = arrow_table.to_pandas(zero_copy_only=False).to_numpy()

    # Convert to PyTorch tensor
    if "AIRS-CH0" in path:
        tensor = torch.tensor(numpy_array, dtype=torch.float32, device="cuda").reshape(-1, 32, 356)
    else:
        tensor = torch.tensor(numpy_array, dtype=torch.float32, device="cuda")

    return tensor

def read_calibration(calibration_base_path):
    """
    Read calibration data from a parquet file and return a PyTorch tensor.
    """
    calibration_data=dict()
    calibration_name = ["dark", "dead", "linear_corr", "flat"]
    for name in calibration_name:
        path = os.path.join(calibration_base_path, f"{name}.parquet")
        # Read the parquet file using PyArrow
        arrow_table = pq.read_table(path)

        # Convert to Pandas DataFrame and then to NumPy array
        numpy_array = arrow_table.to_pandas(zero_copy_only=False).to_numpy()

        # Convert to PyTorch tensor
        tensor = torch.tensor(numpy_array, dtype=torch.float32, device="cuda")
        calibration_data[name] = tensor

    return calibration_data
