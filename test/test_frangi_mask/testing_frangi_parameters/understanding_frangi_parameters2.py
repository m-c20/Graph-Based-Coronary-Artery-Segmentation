import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.filters import frangi
from skimage.exposure import rescale_intensity
from skimage import img_as_float

IMAGE_PATH = "546_cropped2.png"

I = img_as_float(imread(IMAGE_PATH, as_gray=True))

alphas = [0.1, 2.9, 4.8]
betas = [0.1, 2.9, 3.8]

fig, axes = plt.subplots(len(alphas), len(betas), figsize=(12, 10))

for i, alpha in enumerate(alphas):
    for j, beta in enumerate(betas):

        Iv = frangi(
            I,
            sigmas=range(1,6),
            alpha=alpha,
            beta=beta,
            gamma=1,
            black_ridges=True
        )

        p2, p98 = np.percentile(Iv, (2, 98))
        Iv = rescale_intensity(Iv, in_range=(p2, p98), out_range=(0,1))

        axes[i, j].imshow(Iv, cmap='viridis')
        axes[i, j].set_title(f"alpha={alpha}, beta={beta}")
        axes[i, j].axis('off')

plt.tight_layout()
plt.show()
