import numpy as np
import matplotlib.pyplot as plt
import os

from skimage.io import imread
from improcess import improcess
from vesselWalker import vessel_walker


def load_seeds(seed_path='seeds_for_image.npy'):
    if os.path.exists(seed_path):
        print("Loaded seeds from file.")
        return np.load(seed_path)
    else:
        print("No seeds file found. Running WITHOUT seeds.")
        return np.empty((0, 4), dtype=int)


def parameter_sweep(I_raw, seeds):
    # --- Parameter ranges ---
    alphas = [0.5, 1.5]
    betas = [0.3]
    thresholds = [0.0, 0.2]

    results = []

    for alpha in alphas:
        for beta in betas:
            for th in thresholds:
                print(f"Running alpha={alpha}, beta={beta}, th={th}")

                Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
                    I_raw,
                    ksize=1,
                    kshape='box',
                    ksigma=1.0,
                    alpha=alpha,
                    beta=beta,
                    frangiOpt={
                        'scaleInf': 4,
                        'scaleSup': 5,
                        'scaleRatio': 1,
                        'BoW': True
                    },
                    frangiThres=th,
                    Seeds=seeds
                )

                results.append({
                    'alpha': alpha,
                    'beta': beta,
                    'th': th,
                    'Seg': Seg,
                    'Prob': Prob
                })

    return results


def show_results(results):
    n = len(results)
    cols = 4
    rows = int(np.ceil(n / cols))

    plt.figure(figsize=(16, 4 * rows))

    for i, res in enumerate(results):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(res['Seg'], cmap='gray')
        plt.title(f"a={res['alpha']} b={res['beta']} t={res['th']}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


def show_prob_maps(results):
    n = len(results)
    cols = 4
    rows = int(np.ceil(n / cols))

    plt.figure(figsize=(16, 4 * rows))

    for i, res in enumerate(results):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(res['Prob'], cmap='hot')
        plt.title(f"a={res['alpha']} b={res['beta']} t={res['th']}")
        plt.axis('off')

    plt.tight_layout()
    plt.show()


# --- MAIN ---
if __name__ == "__main__":
    img_path = '546_cropped2.png'

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Cannot find image: {img_path}")

    # --- Load image ---
    I_raw = improcess(img_path, new_scale=1)

    # --- Load seeds (if available) ---
    seeds = load_seeds()

    # --- Run sweep ---
    results = parameter_sweep(I_raw, seeds)

    # --- Show segmentation results ---
    show_results(results)

    # --- Optional: show probability maps ---
    show_prob_maps(results)
