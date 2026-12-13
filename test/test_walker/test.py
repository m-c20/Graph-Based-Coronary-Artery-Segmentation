import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
#from new_walker import vessel_walker
from vesselWalker import vessel_walker
import os
from improcess import improcess
def manual_seed_selection(I):
    plt.figure(figsize=(10,10))
    plt.imshow(I, cmap='gray')
    plt.title("STEP 1: Click BACKGROUND points (Press Enter when done)")
    bg_pts = plt.ginput(n=-1, timeout=0)

    plt.title("STEP 2: Click FOREGROUND points (Press Enter when done)")
    fg_pts = plt.ginput(n=-1, timeout=0)
    plt.close()

    seeds_list = []
    m, n = I.shape

    for x, y in bg_pts:
        ix, iy = int(x), int(y)
        seeds_list.append([ix, iy, iy*n + ix, 0])

    for x, y in fg_pts:
        ix, iy = int(x), int(y)
        seeds_list.append([ix, iy, iy*n + ix, 1])

    if len(seeds_list) == 0:
        return np.empty((0,4), dtype=int)
    return np.array(seeds_list, dtype=int)

# --- EXECUTION ---
if __name__ == "__main__":
    img_path = 'images/'
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Cannot find image: {img_path}")

    #I_raw = imread(img_path, as_gray=True)
    I_raw = improcess(img_path, new_scale=1)
    try:
        seeds = np.load('seeds_for_image.npy')
        print("Loaded seeds from file.")
    except:
        print("No seed file found. Starting manual selection...")
        seeds = manual_seed_selection(I_raw)
        #if seeds.size > 0:
        #    np.save('seeds_for_image.npy', seeds)

    Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
        I_raw, ksize=1, kshape='box', ksigma=1.0,
        alpha=1.0, beta=1.0,
        frangiOpt={'scaleInf':1,'scaleSup':30,'scaleRatio':1,'BoW':True},
        frangiThres=0.0, Seeds=seeds
    )

    # --- Visualization ---
    fig, ax = plt.subplots(1, 3, figsize=(15,5))
    ax[0].imshow(I_raw, cmap='gray')
    ax[0].set_title("Original")

    if seeds.size > 0:
        bg = seeds[seeds[:,3]==0]
        fg = seeds[seeds[:,3]==1]
        if bg.size > 0:
            ax[1].scatter(bg[:,0], bg[:,1], c='blue', s=10, label='BG')
        if fg.size > 0:
            ax[1].scatter(fg[:,0], fg[:,1], c='green', s=10, label='FG')

    ax[1].imshow(Prob, cmap='hot')
    ax[1].set_title("Probability Map + Seeds")

    ax[2].imshow(Seg, cmap='gray')
    ax[2].set_title(f"Final Segmentation (Theta: {FinalTheta:.3f})")
    plt.show()
