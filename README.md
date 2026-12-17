# Histogram Equalization Utilities

Small, dependency-light NumPy helpers for building a **histogram equalization lookup table** for 8-bit grayscale images.

Given a 256-bin histogram, the functions compute the cumulative distribution function (CDF) and the transformation table that maps each input gray level to its equalized output level.

## Features

- Pure NumPy, no other dependencies
- Standard equalization formula using `cdf_min` (the first non-zero CDF value)
- Safe handling of edge cases (empty histogram, single gray level)
- Always returns a `uint8` lookup table of length 256

## Requirements

- Python 3.8+
- NumPy

```bash
pip install numpy
```

## Usage

```python
import numpy as np
from equalization import calculate_transformation_table  # adjust to your module name

# Example: grayscale image as a uint8 array
image = np.random.randint(0, 256, size=(128, 128), dtype=np.uint8)

# 1. Build a 256-bin histogram
histogram, _ = np.histogram(image, bins=256, range=(0, 256))

# 2. Compute the lookup table
table = calculate_transformation_table(histogram)

# 3. Apply it to the image
equalized = table[image]
```

## API

### `calculate_cdf(histogram)`

Returns the cumulative sum of the histogram.

| Parameter   | Type                  | Description                    |
|-------------|-----------------------|--------------------------------|
| `histogram` | 1-D `np.ndarray` (256)| Pixel counts per gray level    |

**Returns:** 1-D `np.ndarray` containing the CDF.

### `calculate_transformation_table(histogram)`

Returns the lookup table that maps input gray levels to equalized output levels:

```
T[i] = round( (cdf[i] - cdf_min) / (total_pixels - cdf_min) * 255 )
```

where `cdf_min` is the first non-zero value of the CDF and `total_pixels` is the last CDF value. Results are clipped to `[0, 255]`.

| Parameter   | Type                  | Description                    |
|-------------|-----------------------|--------------------------------|
| `histogram` | 1-D `np.ndarray` (256)| Pixel counts per gray level    |

**Returns:** `np.ndarray` of shape `(256,)` and dtype `uint8`.

## Edge cases

| Input                                   | Behavior                                              |
|-----------------------------------------|-------------------------------------------------------|
| Empty histogram (all zeros)             | Returns an all-zero table                             |
| Only one gray level present             | Returns the identity mapping (image is unchanged)     |

For a constant image, equalization is mathematically undefined (division by zero), so the identity mapping is used. If you would rather get a black image, replace `np.arange(256, dtype=np.uint8)` with `np.zeros(256, dtype=np.uint8)` in that branch.

## Testing

A quick sanity check:

```python
import numpy as np

# Constant image: should not produce NaNs or warnings
hist = np.zeros(256, dtype=int)
hist[100] = 1000
assert np.array_equal(calculate_transformation_table(hist), np.arange(256))

# Empty histogram
assert not calculate_transformation_table(np.zeros(256, dtype=int)).any()

# Output is monotonic non-decreasing for a normal histogram
hist, _ = np.histogram(np.random.randint(0, 256, 10_000), bins=256, range=(0, 256))
table = calculate_transformation_table(hist)
assert table.dtype == np.uint8 and np.all(np.diff(table.astype(int)) >= 0)
```

## License

Add your license here (e.g. MIT).
