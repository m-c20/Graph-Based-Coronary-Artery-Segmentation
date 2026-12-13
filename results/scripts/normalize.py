import os
import numpy as np
from skimage.io import imread, imsave

# --- Parameters ---
input_dir = "masks"
output_dir = "cropped_masks_gold"
tol = 5  # pixel values <= tol are considered black

os.makedirs(output_dir, exist_ok=True)

crop_left, crop_right = 20, 10
crop_top, crop_bottom = 11,11
# --- Process all images ---
image_files = [f for f in os.listdir(input_dir)
               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]

for img_name in image_files:
    img_path = os.path.join(input_dir, img_name)
    img = imread(img_path)

    cropped = cropped = img[crop_top:img.shape[0]-crop_bottom, crop_left:img.shape[1]-crop_right]

    save_path = os.path.join(output_dir, img_name)
    imsave(save_path, cropped)

print(f"All images cropped and saved to {output_dir}")
