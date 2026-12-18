import numpy as np


def divide_region(image: np.ndarray, block_size: int = 8) -> list[np.ndarray]:
    """Divide a 2D grayscale image into non-overlapping blocks of size block_size x block_size."""
    height, width = image.shape
    regions = []
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            region = image[row : row + block_size, col : col + block_size]
            regions.append(region)
    return regions
