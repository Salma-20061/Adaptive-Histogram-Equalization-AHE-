import numpy as np
from regions import divide_region
from histogram import calculate_histogram
from cdf import calculate_transformation_table
from median_filter import apply_median_filter


def apply_intensity_transformation(
    region: np.ndarray, transformation_table: np.ndarray
) -> np.ndarray:
    """Map pixel intensities in a region using the transformation lookup table."""
    return transformation_table[region]


def assemble_image(
    regions: list[np.ndarray],
    image_shape: tuple[int, int],
    block_size: int = 64,
) -> np.ndarray:
    """Reassemble transformed regions back into a full image."""
    height, width = image_shape
    enhanced_image = np.zeros((height, width), dtype=np.uint8)

    idx = 0
    for row in range(0, height, block_size):
        for col in range(0, width, block_size):
            if idx >= len(regions):
                break

            region = regions[idx]
            r_h, r_w = region.shape
            enhanced_image[row : row + r_h, col : col + r_w] = region
            idx += 1

    return enhanced_image


def run_ahe(
    image: np.ndarray,
    block_size: int = 64,
    denoise: bool = True,
    kernel_size: int = 3,
) -> np.ndarray:
    """Denoise a low-contrast noisy image and apply interpolated CLAHE."""
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer.")

    # Step 1: Remove noise first so CLAHE does not amplify noise spikes
    working_image = (
        apply_median_filter(image, kernel_size=kernel_size) if denoise else image
    )

    height, width = working_image.shape
    regions = divide_region(working_image, block_size=block_size)

    # Step 2: Compute clipped transformation table for each tile
    tables = [
        calculate_transformation_table(calculate_histogram(region))
        for region in regions
    ]

    n_rows = (height + block_size - 1) // block_size
    n_cols = (width + block_size - 1) // block_size
    table_grid = np.array(tables, dtype=np.float64).reshape(n_rows, n_cols, 256)

    # Step 3: Bilinearly interpolate across neighboring tile centers
    row_centers = np.arange(n_rows) * block_size + block_size / 2.0
    col_centers = np.arange(n_cols) * block_size + block_size / 2.0

    ry = np.interp(np.arange(height), row_centers, np.arange(n_rows))
    cx = np.interp(np.arange(width), col_centers, np.arange(n_cols))

    r0 = np.floor(ry).astype(int)
    c0 = np.floor(cx).astype(int)
    r1 = np.minimum(r0 + 1, n_rows - 1)
    c1 = np.minimum(c0 + 1, n_cols - 1)

    wy = (ry - r0)[:, None]
    wx = (cx - c0)[None, :]

    top = (1 - wx) * table_grid[r0[:, None], c0[None, :], working_image] + wx * table_grid[r0[:, None], c1[None, :], working_image]
    bot = (1 - wx) * table_grid[r1[:, None], c0[None, :], working_image] + wx * table_grid[r1[:, None], c1[None, :], working_image]
    enhanced = (1 - wy) * top + wy * bot

    return np.clip(np.round(enhanced), 0, 255).astype(np.uint8)