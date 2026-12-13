import os
import numpy as np
from PIL import Image
import csv

PRED_DIR = "outputs9_alpha0.7_beta0.4_sigma4,15/seg"
GT_DIR = "cropped_masks_gold/"
OUTPUT_CSV = "segmentation_metrics.csv"

def load_mask(path):
    img = Image.open(path).convert("L")
    arr = np.array(img)
    return (arr > 0).astype(np.uint8)

def compute_metrics(pred, gt):
    assert pred.shape == gt.shape, "Shape mismatch!"

    TP = np.sum((pred == 1) & (gt == 1))
    TN = np.sum((pred == 0) & (gt == 0))
    FP = np.sum((pred == 1) & (gt == 0))
    FN = np.sum((pred == 0) & (gt == 1))

    eps = 1e-8

    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    dice = 2 * TP / (2 * TP + FP + FN + eps)

    return dice, f1, recall, precision, accuracy

def get_gt_filename(pred_filename):
    # "123_seg.png" -> "123.png"
    base = pred_filename.replace("_seg.png", "")
    return base + ".png"

def main():
    pred_files = sorted(os.listdir(PRED_DIR))

    results = []

    global_metrics = {
        "dice": [],
        "f1": [],
        "recall": [],
        "precision": [],
        "accuracy": []
    }

    for fname in pred_files:
        if not fname.endswith(".png"):
            continue

        pred_path = os.path.join(PRED_DIR, fname)
        gt_name = get_gt_filename(fname)
        gt_path = os.path.join(GT_DIR, gt_name)

        if not os.path.exists(gt_path):
            print(f"Missing GT for: {fname} expected {gt_name}")
            continue

        pred = load_mask(pred_path)
        gt = load_mask(gt_path)

        dice, f1, recall, precision, accuracy = compute_metrics(pred, gt)

        results.append([fname, round(dice,3), round(f1,3), round(recall,3), 
	round(precision,3), round(accuracy,3)])

        global_metrics["dice"].append(dice)
        global_metrics["f1"].append(f1)
        global_metrics["recall"].append(recall)
        global_metrics["precision"].append(precision)
        global_metrics["accuracy"].append(accuracy)

    # Global averages
    mean_dice = round( np.mean(global_metrics["dice"]),3)
    mean_f1 = round(np.mean(global_metrics["f1"]),3)
    mean_recall = round(np.mean(global_metrics["recall"]),3)
    mean_precision = round(np.mean(global_metrics["precision"]),3)
    mean_accuracy = round(np.mean(global_metrics["accuracy"]),3)

    # Save CSV
    with open(OUTPUT_CSV, mode='w', newline='') as f:
        writer = csv.writer(f)

        writer.writerow(["image", "dice", "f1", "recall", "precision", "accuracy"])

        for row in results:
            writer.writerow(row)

        writer.writerow([])
        writer.writerow(["GLOBAL_MEAN", mean_dice, mean_f1, mean_recall, mean_precision, mean_accuracy])

    print("Results saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
