import sys
import tkinter as tk
import numpy as np

from regions import divide_region
from histogram import calculate_histogram
from cdf import calculate_cdf, calculate_transformation_table
from ahe import run_ahe
from gui import AHEApp


def run_self_tests() -> None:
    """Basic integration and sanity tests for the AHE pipeline."""
    # 1. Test region division on non-divisible dimensions (e.g., 18x20 with 8x8 blocks -> 3x3 = 9 regions)
    dummy = np.random.randint(0, 256, size=(18, 20), dtype=np.uint8)
    regions = divide_region(dummy, block_size=8)
    assert len(regions) == 9, f"Expected 9 regions, got {len(regions)}"

    # 2. Test histogram & CDF properties
    hist = calculate_histogram(regions[0])
    assert hist.shape == (256,)
    assert hist.sum() == regions[0].size

    cdf = calculate_cdf(hist)
    assert cdf[-1] == regions[0].size

    # 3. Test uniform region edge case (all pixels identical)
    uniform_block = np.full((8, 8), 120, dtype=np.uint8)
    uniform_table = calculate_transformation_table(calculate_histogram(uniform_block))
    assert uniform_table.dtype == np.uint8 and uniform_table.shape == (256,)

    # 4. Test end-to-end AHE output shape and dtype
    enhanced = run_ahe(dummy, block_size=8)
    assert enhanced.shape == dummy.shape, f"Shape mismatch: {enhanced.shape} vs {dummy.shape}"
    assert enhanced.dtype == np.uint8

    print("All integration tests passed successfully.")


def launch_gui() -> None:
    """Start the Tkinter AHE GUI application."""
    root = tk.Tk()
    AHEApp(root)
    root.mainloop()


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_self_tests()
    else:
        launch_gui()
