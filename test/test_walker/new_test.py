import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
import matplotlib.cm as cm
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
    input_dir = "images"
    output_dir = "outputs"

    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    print(f"Found {len(image_files)} images.")

    for img_name in image_files:
        print(f"\nProcessing: {img_name}")

        img_path = os.path.join(input_dir, img_name)

        # Load and preprocess
        I_raw = improcess(img_path, new_scale=1)

        # No seeds → automatic mode
        seeds = np.empty((0,4), dtype=int)

        # Run vessel walker
        Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
            I_raw,
            ksize=1,
            kshape='box',
            ksigma=1.0,
            alpha=0.5,
            beta=0.3,
            frangiOpt={'scaleInf':4,'scaleSup':15,'scaleRatio':1,'BoW':True},
            frangiThres=0.0,
            Seeds=seeds
        )

        # --- Save outputs ---
        base_name = os.path.splitext(img_name)[0]


        # Normalize Prob to [0,1]
        Prob_norm = (Prob - Prob.min()) / (Prob.max() - Prob.min() + 1e-8)

        # Convert to RGB using a colormap (e.g., 'jet', 'hot', 'viridis')
        Prob_rgb = cm.jet(Prob_norm)[:, :, :3]  # drop alpha channel

        # Save RGB image
        plt.imsave(os.path.join(output_dir, f"{base_name}_prob_rgb.png"), Prob_rgb)

        # Keep segmentation if needed
        #plt.imsave(os.path.join(output_dir, f"{base_name}_seg.png"), Seg, cmap='gray')
        #plt.imsave(os.path.join(output_dir, f"{base_name}_prob.png"), Prob, cmap='hot')
        plt.imsave(os.path.join(output_dir, f"{base_name}_seg.png"), Seg, cmap='gray')
        #plt.imsave(os.path.join(output_dir, f"{base_name}_vness.png"), Vness, cmap='gray')
        #plt.imsave(os.path.join(output_dir, f"{base_name}_frangi.png"), FMap, cmap='gray')

    print("\nDone processing all images.")
