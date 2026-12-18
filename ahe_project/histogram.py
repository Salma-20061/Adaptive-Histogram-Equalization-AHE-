import numpy as np


def calculate_histogram(region: np.ndarray) -> np.ndarray:
    """Calculate the 256-bin intensity histogram for a grayscale region."""
    histogram = np.zeros(256, dtype=np.int64)
    for pixel in region.flatten():
        histogram[pixel] += 1
    return histogram
