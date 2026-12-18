# Adaptive Histogram Equalization (CLAHE)

A desktop app that enhances the local contrast of images using **Contrast Limited Adaptive Histogram Equalization**, with optional median-filter denoising. The CLAHE algorithm is implemented from scratch with NumPy, and the GUI is built with Tkinter.

## 📋 Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Tests](#tests)
- [Project Structure](#project-structure)
- [Limitations](#limitations)

## Features

- Load PNG, JPG, JPEG and BMP images (converted to grayscale)
- Optional median filter with 3×3, 5×5, 7×7 or 9×9 windows
- CLAHE with bilinear interpolation between tiles to reduce block artifacts
- Side-by-side view of the original and enhanced images
- Histogram comparison using Matplotlib
- Save the result as PNG or JPEG

## How It Works

1. **Grayscale conversion**: the input image is converted to 8-bit grayscale.
2. **Denoising (optional)**: a median filter removes noise before it can be amplified.
3. **Tiling**: the image is divided into 64×64 blocks.
4. **Histogram clipping**: each block's histogram is clipped at 3.0 times the average bin count, and the excess is redistributed across all bins.
5. **Mapping**: a lookup table is built from each block's cumulative distribution function (CDF).
6. **Interpolation**: each pixel is mapped by blending the tables of the neighboring blocks.

## Requirements

- Python 3.10 or newer
- NumPy (1.20 or newer)
- Pillow
- Matplotlib
- Tkinter (included with most Python installers)

On Debian or Ubuntu, you may need to install Tkinter support separately:

```bash
sudo apt install python3-tk python3-pil.imagetk
```

## Installation

```bash
git clone [https://github.com/habibasaidabdo-cyber/Adaptive-Histogram-Equalization-AHE-.git](https://github.com/habibasaidabdo-cyber/Adaptive-Histogram-Equalization-AHE-.git)
cd Adaptive-Histogram-Equalization-AHE-/ahe_project
pip install numpy pillow matplotlib
```

## Usage

```bash
python main.py
```

1. Click **Upload Image**.
2. Choose a median filter option.
3. Click **Enhance Image**.
4. Click **Show Histogram** to compare the results, or **Save Image** to export.

| Filter option      | Window size |
|--------------------|-------------|
| No filter          | none        |
| Light noise        | 3×3 (default) |
| Medium noise       | 5×5         |
| Heavy noise        | 7×7         |
| Very heavy noise   | 9×9         |

Larger windows remove more noise but also blur more fine detail.

### Use it from Python

```python
from PIL import Image
from image_utils import load_image, to_grayscale
from ahe import run_ahe

image = to_grayscale(load_image("input.png"))
result = run_ahe(image, block_size=64, denoise=True, kernel_size=3)
Image.fromarray(result).save("output.png")
```

## Tests

```bash
python main.py --test
```

This runs basic checks on tiling, histograms, CDF calculation and output shape and type.

## Project Structure

```text
Adaptive-Histogram-Equalization-AHE-/
├── README.md
└── ahe_project/
    ├── ahe.py             # CLAHE pipeline and interpolation
    ├── cdf.py             # Clipping, CDF and lookup tables
    ├── gui.py             # Tkinter interface
    ├── histogram.py       # Histogram calculation
    ├── image_utils.py     # Image loading and grayscale conversion
    ├── main.py            # Entry point and self-tests
    ├── median_filter.py   # Median filter
    ├── regions.py         # Splits the image into blocks
    └── visualization.py   # Histogram plots
```

| File               | Purpose |
|--------------------|---------|
| `main.py`          | Entry point and self-tests |
| `gui.py`           | Tkinter interface |
| `ahe.py`           | CLAHE pipeline and interpolation |
| `regions.py`       | Splits the image into blocks |
| `histogram.py`     | Histogram calculation |
| `cdf.py`           | Clipping, CDF and lookup tables |
| `median_filter.py` | Median filter |
| `image_utils.py`   | Image loading and grayscale conversion |
| `visualization.py` | Histogram plots |

## Limitations

- Output is grayscale only.
- Block size and clip limit cannot be changed from the GUI.
- Large images can be slow to process, and large median windows use a lot of memory.
