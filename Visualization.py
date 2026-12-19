
import matplotlib.pyplot as plt
import numpy as np


def show_histograms(original, enhanced):

    # Convert images to arrays
    original = np.array(original)
    enhanced = np.array(enhanced)

    # Calculate histograms
    hist_original = np.bincount(original.flatten(), minlength=256)
    hist_enhanced = np.bincount(enhanced.flatten(), minlength=256)

    # Create two plots
    plt.figure(figsize=(12, 5))

    # Original histogram
    plt.subplot(1, 2, 1)
    plt.plot(hist_original, color='black')
    plt.title("Original Image")
    plt.xlabel("Brightness")
    plt.ylabel("Number of Pixels")

    # Enhanced histogram
    plt.subplot(1, 2, 2)
    plt.plot(hist_enhanced, color='blue')
    plt.title("Enhanced Image (AHE)")
    plt.xlabel("Brightness")
    plt.ylabel("Number of Pixels")

    plt.tight_layout()
    plt.show()

    
