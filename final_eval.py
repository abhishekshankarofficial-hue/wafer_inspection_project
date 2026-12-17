from collections import defaultdict
import cv2
import numpy as np
from tiling import tiled_predict, make_tflite_infer
from scope import train_names, test_names, defect_of, DEFECTS

THR = 0.5
infer = make_tflite_infer("unet_wafer_tile_int8.tflite")


def metrics(p, g):
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    s = p.sum() + g.sum()
    iou = 1.0 if union == 0 else inter / union
    dice = 1.0 if s == 0 else 2 * inter / s
    return dice, iou


for label, names in (("HELD-OUT TEST (final result)", test_names()), ("TRAIN (for comparison)", train_names())):
    by = defaultdict(list)
    for n in names:
        img = cv2.imread(f"dataset/images/{n}", 0).astype(np.float32) / 255.0
        gt = cv2.imread("dataset/masks/" + n.replace("wafer_", "mask_"), 0) > 127
        by[defect_of(n)].append(metrics(tiled_predict(img, infer) > THR, gt))
    allm = np.array([m for v in by.values() for m in v])
    print(f"\n{label}: {len(allm)} images (INT8 model)")
    print(f"  overall  Dice={allm[:, 0].mean():.4f}  IoU={allm[:, 1].mean():.4f}")
    for k in DEFECTS:
        a = np.array(by[k])
        print(f"  {k:24} n={len(a):3}  Dice={a[:, 0].mean():.4f}  IoU={a[:, 1].mean():.4f}")