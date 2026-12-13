import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.io import imread
from vesselWalker import vessel_walker
from improcess import improcess

# --- Paths ---
input_dir = "cropped_images/"
output_dir = "outputs9_alpha0.7_beta0.4_sigma4,15"
seg_dir = os.path.join(output_dir, "seg")
rgb_dir = os.path.join(output_dir, "prob_rgb")

os.makedirs(seg_dir, exist_ok=True)
os.makedirs(rgb_dir, exist_ok=True)

# --- Find images ---
image_files = [f for f in os.listdir(input_dir)
               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

print(f"Found {len(image_files)} images.")

# --- Run vessel_walker on each image ---
for img_name in image_files:
    print(f"\nProcessing: {img_name}")
    img_path = os.path.join(input_dir, img_name)

    # Load and preprocess
    I_raw = improcess(img_path, new_scale=1)

    # No seeds → automatic mode
    seeds = np.empty((0, 4), dtype=int)

    # Run vessel walker
    Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
        I_raw,
        ksize=1,
        kshape='box',
        ksigma=1.0,
        alpha=0.7,
        beta=0.4,
        frangiOpt={'scaleInf':4, 'scaleSup':15, 'scaleRatio':1, 'BoW':True},
        frangiThres=0.0,
        Seeds=seeds
    )

    base_name = os.path.splitext(img_name)[0]

    # --- Save Segmentation (binary) ---
    Seg_bin = (Seg > 0).astype(np.uint8) * 255
    seg_path = os.path.join(seg_dir, f"{base_name}_seg.png")
    plt.imsave(seg_path, Seg_bin, cmap='gray')
    
    # --- Save RGB Probability Map ---
    #Prob_norm = (Prob - Prob.min()) / (Prob.max() - Prob.min() + 1e-8)
    #Prob_rgb = cm.jet(Prob_norm)[:, :, :3]  # drop alpha
    #rgb_path = os.path.join(rgb_dir, f"{base_name}_prob_rgb.png")
    #plt.imsave(rgb_path, Prob_rgb)

print("\nAll images processed. Outputs saved to:")
print(f"Segmentation masks ->{seg_dir}")
print(f"RGB probability maps -> {rgb_dir}")
