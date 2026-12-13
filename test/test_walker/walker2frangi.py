from computeLaplacian import compute_laplacian
from getKernel import get_kernel
import numpy as np
from skimage.filters import frangi, threshold_otsu, gaussian
from scipy.sparse import diags
from improcess import improcess
from scipy.sparse.linalg import spsolve
from skimage.exposure import rescale_intensity


def vessel_walker(I, ksize, kshape, ksigma, frangiOpt, frangiThres,
                  alpha, beta, theta=0, showFigs=False, imgNb=0, Seeds=None):

    h, w = I.shape
    d = h * w

    if Seeds is None:
        Seeds = np.empty((0, 4), dtype=int)
        print("No seeds provided. Automatic segmentation.")

    num_seeds = Seeds.shape[0]

    # --- Laplacian ---
    L, W = compute_laplacian(I, ksigma, ksize, kshape)

    # --- Helper normalization ---
    def normalize(img):
        p2, p98 = np.percentile(img, (2, 98))
        return rescale_intensity(img, in_range=(p2, p98), out_range=(0, 1))

    # --- Frangi on small scales (2–7) ---
    frangi_small = frangi(
        I,
        scale_range=(3, 7),
        scale_step=frangiOpt['scaleRatio'],
        alpha=0.5,
        beta=0.5,
        gamma=1,
        black_ridges=frangiOpt['BoW']
    )

    # --- Frangi on large scales (6–15) ---
    frangi_large = frangi(
        I,
        scale_range=(7, 15),
        scale_step=frangiOpt['scaleRatio'],
        alpha=0.5,
        beta=0.5,
        gamma=1,
        black_ridges=frangiOpt['BoW']
    )

    w_small = 0.5
    w_large = 0.5

    frangiMap = w_small * frangi_small + w_large * frangi_large
    frangiMap = normalize(frangiMap)
    frangiMap = gaussian(frangiMap, sigma=2)
    vness = frangiMap.copy()

    if frangiThres > 0:
        vness = (vness > frangiThres).astype(float)

    b = vness.reshape(-1)
    B = diags(b, 0)

    M = L + alpha * diags(np.ones(d, dtype=float)) + (beta - alpha) * B

    if num_seeds > 0:
        SeededPixels = Seeds[:, 2]
        UnseededPixels = np.setdiff1d(np.arange(d), SeededPixels)

        Y = Seeds[:, 3].astype(float)
        Y = Y * vness.max()

        Mlu = M[SeededPixels, :][:, UnseededPixels]
        Mu = M[UnseededPixels, :][:, UnseededPixels]
        Bu = b[UnseededPixels]

        X = spsolve(Mu, beta * Bu - Mlu.T @ Y)

        ImageProb = np.zeros(d)
        ImageProb[UnseededPixels] = X
        ImageProb[SeededPixels] = Y
        ImageProb = np.clip(ImageProb.reshape(h, w), 0, 1)

    else:
        ImageProb = spsolve(M, beta * b)
        ImageProb = ImageProb.reshape(h, w)

    if theta <= 0:
        theta = threshold_otsu(ImageProb)

    ImageSeg = (ImageProb > theta).astype(int)

    return ImageProb, ImageSeg, vness, theta, frangiMap, Seeds
