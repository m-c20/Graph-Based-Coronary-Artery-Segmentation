import numpy as np
import matplotlib.pyplot as plt
import os

from improcess import improcess
from vesselWalker import vessel_walker


def save_prob_and_seg(input_dir="images", output_dir="outputs"):

    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(input_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

    print(f"Found {len(image_files)} images.")

    for img_name in image_files:
        print(f"Processing: {img_name}")

        img_path = os.path.join(input_dir, img_name)

        # preprocess
        I = improcess(img_path, new_scale=1)

        # automatic mode (no seeds)
        seeds = np.empty((0, 4), dtype=int)

        # run vessel walker
        Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
            I,
            ksize=1,
            kshape='box',
            ksigma=1.0,
            alpha=1.2,
            beta=0.5,
            frangiOpt={'scaleInf': 4, 'scaleSup': 15, 'scaleRatio': 1, 'BoW': True},
            frangiThres=0.0,
            Seeds=seeds
        )

        # -------- PROBABILITY MAP (RGB) --------
        Prob_norm = (Prob - Prob.min()) / (Prob.max() - Prob.min() + 1e-8)
        prob_rgb = plt.cm.jet(Prob_norm)[:, :, :3]

        # -------- SEGMENTATION --------
        Seg = (Seg > 0).astype(float)  # ensure clean binary

        # -------- SAVE --------
        base_name = os.path.splitext(img_name)[0]

        plt.imsave(os.path.join(output_dir, f"{base_name}_prob.png"), prob_rgb)
        plt.imsave(os.path.join(output_dir, f"{base_name}_seg.png"), Seg, cmap='gray')

    print("Done.")


if __name__ == "__main__":
    save_prob_and_seg(input_dir="images", output_dir="outputs")
