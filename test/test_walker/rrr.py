import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread, imsave
from vesselWalker import vessel_walker
import os
from improcess import improcess

# --- EXECUTION ---
if __name__ == "__main__":
    input_dir = "."
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    print(f"Found {len(image_files)} images.")

    # Parameter ranges
    alpha_values = [0.5, 1.0, 1.5]
    beta_values = [0.3, 0.7, 1.0]

    for img_name in image_files:
        print(f"\nProcessing: {img_name}")
        img_path = os.path.join(input_dir, img_name)

        I_raw = improcess(img_path, new_scale=1)
        seeds = np.empty((0,4), dtype=int)

        for alpha in alpha_values:
            for beta in beta_values:
                print(f"  Testing alpha={alpha}, beta={beta}")

                Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
                    I_raw,
                    ksize=1,
                    kshape='box',
                    ksigma=1.0,
                    alpha=alpha,
                    beta=beta,
                    frangiOpt={
                        'scaleInf': 3,
                        'scaleSup': 15,
                        'scaleRatio': 1,
                        'BoW': True
                    },
                    frangiThres=0.0,
                    Seeds=seeds
                )

                # Save segmentation and Frangi map
                base_name = os.path.splitext(img_name)[0]
                seg_path = os.path.join(output_dir, f"{base_name}_a{alpha}_b{beta}_Seg.png")
                fmap_path = os.path.join(output_dir, f"{base_name}_a{alpha}_b{beta}_FMap.png")

                imsave(seg_path, (Seg * 255).astype(np.uint8))   # scale to 0-255
                imsave(fmap_path, (FMap * 255).astype(np.uint8))

    print("\nAll results saved in folder:", output_dir)
