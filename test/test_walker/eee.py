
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

    # =========================
    # PARAMETER RANGES
    # =========================
    alpha_values = [0.5, 1.0, 1.5]
    beta_values = [0.3, 0.7]

    frangi_thresholds = [0.0, 0.1, 0.2]   # <-- noise removal (VERY important)
    ksigma_values = [0.5, 1.0, 2.0]       # <-- smoothing strength

    scaleInf_values = [2, 3]
    scaleSup_values = [10, 15]

    theta_values = [-1, 0.2, 0.3]  # -1 = use Otsu

    # =========================
    # LOOP
    # =========================
    for img_name in image_files:
        print(f"\nProcessing: {img_name}")
        img_path = os.path.join(input_dir, img_name)

        I_raw = improcess(img_path, new_scale=1)
        seeds = np.empty((0,4), dtype=int)

        for alpha in alpha_values:
            for beta in beta_values:
                for frangiThres in frangi_thresholds:
                    for ksigma in ksigma_values:
                        for scaleInf in scaleInf_values:
                            for scaleSup in scaleSup_values:
                                for theta in theta_values:

                                    # skip invalid scale ranges
                                    if scaleSup <= scaleInf:
                                        continue

                                    print(f"  a={alpha}, b={beta}, ft={frangiThres}, "
                                          f"ks={ksigma}, sI={scaleInf}, sS={scaleSup}, th={theta}")

                                    Prob, Seg, Vness, FinalTheta, FMap, SeedsUsed = vessel_walker(
                                        I_raw,
                                        ksize=1,
                                        kshape='box',
                                        ksigma=ksigma,
                                        alpha=alpha,
                                        beta=beta,
                                        theta=theta,
                                        frangiOpt={
                                            'scaleInf': scaleInf,
                                            'scaleSup': scaleSup,
                                            'scaleRatio': 1,
                                            'BoW': True
                                        },
                                        frangiThres=frangiThres,
                                        Seeds=seeds
                                    )

                                    # Save outputs
                                    base_name = os.path.splitext(img_name)[0]

                                    tag = (f"a{alpha}_b{beta}_ft{frangiThres}_"
                                           f"ks{ksigma}_sI{scaleInf}_sS{scaleSup}_th{theta}")

                                    seg_path = os.path.join(output_dir, f"{base_name}_{tag}_Seg.png")
                                    fmap_path = os.path.join(output_dir, f"{base_name}_{tag}_FMap.png")

                                    imsave(seg_path, (Seg * 255).astype(np.uint8))
                                    imsave(fmap_path, (FMap * 255).astype(np.uint8))

    print("\nAll results saved in folder:", output_dir)

