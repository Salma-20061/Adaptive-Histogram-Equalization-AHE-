import numpy as np

def calculate_cdf(histogram: np.ndarray) -> np.ndarray:
    return np.cumsum(histogram)


def clip_histogram(histogram: np.ndarray, clip_limit: float = 3.0) -> np.ndarray:
    hist = histogram.astype(np.int64).copy()
    total_pixels = hist.sum()
    if total_pixels == 0:
        return hist

    limit = max(1, int(round(clip_limit * (total_pixels / 256.0))))

    excess = np.maximum(hist - limit, 0).sum()
    if excess == 0:
        return hist

    hist = np.minimum(hist, limit)
    redistribute = excess // 256
    remainder = excess % 256

    hist += redistribute
    if remainder > 0:
        step = max(1, 256 // remainder)
        hist[: remainder * step : step] += 1

    return hist


def calculate_transformation_table(
    histogram: np.ndarray, clip_limit: float | None = 3.0
) -> np.ndarray:
    if clip_limit is not None:
        histogram = clip_histogram(histogram, clip_limit=clip_limit)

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
