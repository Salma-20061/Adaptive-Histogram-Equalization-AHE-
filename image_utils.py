from PIL import Image
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Open an image file and return it as a NumPy array."""
    image = Image.open(path)
    return np.array(image)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an image array to 2D grayscale (uint8)."""
    grayscale_image = Image.fromarray(image).convert("L")
    return np.array(grayscale_image, dtype=np.uint8)
