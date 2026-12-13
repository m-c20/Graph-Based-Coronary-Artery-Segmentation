import json
import numpy as np
import cv2
import os


def coco_to_masks(json_path, output_dir="masks", only_category=None):
    # --- Load JSON ---
    with open(json_path, 'r') as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    # --- Group annotations by image_id ---
    annotations_by_image = {}
    for ann in data['annotations']:
        if only_category is not None and ann['category_id'] != only_category:
            continue

        img_id = ann['image_id']
        annotations_by_image.setdefault(img_id, []).append(ann)

    # --- Process each image ---
    for img in data['images']:
        img_id = img['id']
        h = img['height']
        w = img['width']
        filename = img['file_name']

        mask = np.zeros((h, w), dtype=np.uint8)

        anns = annotations_by_image.get(img_id, [])

        for ann in anns:
            for seg in ann['segmentation']:
                pts = np.array(seg).reshape(-1, 2)
                pts = np.round(pts).astype(np.int32)

                cv2.fillPoly(mask, [pts], 1)

        # --- Save mask ---
        out_name = os.path.splitext(filename)[0] + "_mask.png"
        out_path = os.path.join(output_dir, out_name)

        cv2.imwrite(out_path, mask * 255)

        print(f"Saved: {out_path}")


# --- MAIN ---
if __name__ == "__main__":
    json_path = "annotations.json"

    # Only stenosis (category_id = 26)
    coco_to_masks(json_path, output_dir="masks", only_category=26)
