import numpy as np

def time_binning(data, bin_size):
    """
    Perform time binning on the data.

    Args:
        data (np.ndarray): Input data to be binned.
        bin_size (int): Size of each bin.

    Returns:
        np.ndarray: Binned data.
    """
    n_timesteps, n_features = data.shape
    n_bins = n_timesteps // bin_size

    if n_timesteps % bin_size != 0:
        data = data[:n_bins * bin_size, :] #If we cannot divide evenly, we drop the last few rows

    reshaped_data = data.reshape(n_bins, bin_size, n_features)
    binned_data = reshaped_data.mean(axis=1)

    return binned_data