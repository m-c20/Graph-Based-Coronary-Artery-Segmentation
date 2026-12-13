import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.filters import frangi, gaussian
from skimage.exposure import rescale_intensity, equalize_adapthist
from skimage.morphology import remove_small_objects
from skimage import img_as_float

# ----------------------------
# SETTINGS YOU CAN CHANGE
# ----------------------------
IMAGE_PATH = "7_cropped2.png"

USE_CLAHE = True

SIGMA_RANGES = [
    range(2,8),
    range(3,15),
    range(7,20)
]

GAMMAS = [0.1,100]

THRESHOLDS = [0.05, 0.08, 0.12, 0.2]

GAUSSIAN_SIGMA = 2.5
MIN_SIZE = 450
# ----------------------------


def process_frangi(I, sigmas, gamma, threshold):
    Iv = frangi(
        I,
        sigmas=sigmas,
        alpha=0.5,
        beta=0.5,
        gamma=gamma,
        black_ridges=True
    )

    # contrast stretch
   p2, p98 = np.percentile(Iv, (2, 98))
   Iv = rescale_intensity(Iv, in_range=(p2, p98), out_range=(0,1))

    # smooth
    Iv = gaussian(Iv, sigma=GAUSSIAN_SIGMA)

    # threshold
    mask = Iv > threshold

    # remove noise
    mask = remove_small_objects(mask, max_size=MIN_SIZE)

    return Iv, mask


# ----------------------------
# Load image
# ----------------------------
I = img_as_float(imread(IMAGE_PATH, as_gray=True))

if USE_CLAHE:
    I = equalize_adapthist(I, clip_limit=0.03)

# ----------------------------
# Visualization
# ----------------------------
rows = len(SIGMA_RANGES)
cols = len(GAMMAS)

fig, axes = plt.subplots(rows*2, cols, figsize=(15, 8))

for r, sigmas in enumerate(SIGMA_RANGES):
    for c, gamma in enumerate(GAMMAS):

        Iv, mask = process_frangi(
            I,
            sigmas=sigmas,
            gamma=gamma,
            threshold=THRESHOLDS[3]  # fixed mid threshold
        )

        axes[r*2, c].imshow(Iv, cmap='viridis')
        axes[r*2, c].set_title(f"sig={list(sigmas)[0]}-{list(sigmas)[-1]}, gamma={gamma}")
        axes[r*2, c].axis('off')

        axes[r*2+1, c].imshow(mask, cmap='gray')
        axes[r*2+1, c].axis('off')

plt.tight_layout()
plt.show()
