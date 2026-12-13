import os
import json
import numpy as np
from PIL import Image, ImageDraw

# Paths
DATASET_DIR = "./"  # change to train/test if needed
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
ANNOTATIONS_FILE = os.path.join(DATASET_DIR, ".", "val.json")
MASKS_DIR = os.path.join(DATASET_DIR, "masks")

os.makedirs(MASKS_DIR, exist_ok=True)

# Load JSON
with open(ANNOTATIONS_FILE, "r") as f:
    data = json.load(f)

# Map image_id to filename
images_info = {img['id']: img['file_name'] for img in data['images']}

# Group annotations by image_id
annotations_by_image = {}
for ann in data['annotations']:
    img_id = ann['image_id']
    annotations_by_image.setdefault(img_id, []).append(ann)

# Process each image
for img_id, anns in annotations_by_image.items():
    img_file = images_info[img_id]
    img_path = os.path.join(IMAGES_DIR, img_file)
    img = Image.open(img_path)
    mask = Image.new("L", img.size, 0)  # single channel mask
    draw = ImageDraw.Draw(mask)

    for ann in anns:
        category_id = ann['category_id']
        for seg in ann['segmentation']:
            # Flatten segmentation points and convert to tuple
            poly = [(seg[i], seg[i+1]) for i in range(0, len(seg), 2)]
            draw.polygon(poly, fill=category_id)
    mask_np = np.array(mask)

    # Convert to binary (all vessels = 1)
    mask_bin = (mask_np > 0).astype(np.uint8) * 255

    Image.fromarray(mask_bin).save(os.path.join(MASKS_DIR, img_file))
    # Save mask
    #mask.save(os.path.join(MASKS_DIR, img_file))

print(f"Segmentation masks saved to {MASKS_DIR}")
