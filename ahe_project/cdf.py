import numpy as np


def calculate_cdf(histogram: np.ndarray) -> np.ndarray:
    """Compute the Cumulative Distribution Function (CDF) from a histogram."""
    return np.cumsum(histogram)


# Alias kept for backward compatibility
calculateCdf = calculate_cdf


def calculate_transformation_table(histogram: np.ndarray) -> np.ndarray:
    """Build a 256-entry uint8 lookup table from the histogram CDF."""
    cdf = calculate_cdf(histogram)

    nonzero = cdf[cdf > 0]
    if nonzero.size == 0:
        return np.zeros(256, dtype=np.uint8)

    cdf_min = nonzero[0]
    total_pixels = cdf[-1]

    if total_pixels == cdf_min:
        return np.arange(256, dtype=np.uint8)

    transformation = (cdf - cdf_min) / (total_pixels - cdf_min) * 255
    return np.clip(np.round(transformation), 0, 255).astype(np.uint8)
