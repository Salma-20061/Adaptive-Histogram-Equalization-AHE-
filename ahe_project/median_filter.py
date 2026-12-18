import numpy as np


def apply_median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply a 2D spatial median filter to a grayscale image."""
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer (e.g., 3, 5, 7).")

    pad = kernel_size // 2
    padded = np.pad(image, pad_width=pad, mode="edge")

    # Build a 4D view of all (kernel_size x kernel_size) neighborhoods without copying memory
    height, width = image.shape
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kernel_size, kernel_size))
    reshaped = windows.reshape(height, width, kernel_size * kernel_size)

    filtered = np.median(reshaped, axis=-1)
    return np.clip(np.round(filtered), 0, 255).astype(np.uint8)