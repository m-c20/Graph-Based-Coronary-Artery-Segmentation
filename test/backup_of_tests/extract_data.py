import os
import shutil
import json

# -----------------------------
# CONFIGURATION
# -----------------------------
home_dir = os.path.expanduser("~")
subset_dir = os.path.join(home_dir, "arcade_subset")
images_dir = "/home/mert/segmentation-coronary-artiries/arcade/stenosis/train/images"  # <-- change this
json_file = "/home/mert/segmentation-coronary-artiries/arcade/stenosis/train/annotations/train.json"  # <-- change this
num_images = 10
# -----------------------------

# 1️⃣ Create subset directory
os.makedirs(subset_dir, exist_ok=True)
subset_images_dir = os.path.join(subset_dir, "images")
os.makedirs(subset_images_dir, exist_ok=True)

# 2️⃣ Load full JSON
with open(json_file, "r") as f:
    data = json.load(f)

# 3️⃣ Select first `num_images` images
selected_images = data["images"][:num_images]
selected_ids = [img["id"] for img in selected_images]

# 4️⃣ Copy images to subset folder
for img in selected_images:
    src = os.path.join(images_dir, img["file_name"])
    dst = os.path.join(subset_images_dir, img["file_name"])
    shutil.copy2(src, dst)
print(f"Copied {len(selected_images)} images to {subset_images_dir}")

# 5️⃣ Extract corresponding annotations
subset_annotations = [ann for ann in data["annotations"] if ann["image_id"] in selected_ids]

# 6️⃣ Keep categories
subset_categories = data["categories"]

# 7️⃣ Create small JSON
small_json = {
    "images": selected_images,
    "annotations": subset_annotations,
    "categories": subset_categories
}

small_json_path = os.path.join(subset_dir, "annotations.json")
with open(small_json_path, "w") as f:
    json.dump(small_json, f)

print(f"Created small JSON with {len(subset_annotations)} annotations at {small_json_path}")
print("Subset ready at:", subset_dir)

