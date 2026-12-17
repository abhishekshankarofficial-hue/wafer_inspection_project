import os
import cv2
import numpy as np
import torch
from train import UNet

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THR = 0.5


def load(base, path):
    m = UNet(base=base).to(DEV)
    m.load_state_dict(torch.load(path, map_location=DEV, weights_only=True))
    return m.eval()


def run(model, label):
    dice_defect, empty_ok, frac = [], [], []
    for n in sorted(os.listdir("dataset/images")):
        img = cv2.imread(f"dataset/images/{n}", 0).astype(np.float32) / 255.0
        msk = cv2.imread("dataset/masks/" + n.replace("wafer_", "mask_"), 0) > 127
        with torch.no_grad():
            p = model(torch.tensor(img)[None, None].to(DEV)).squeeze().cpu().numpy() > THR
        if msk.sum() == 0:
            empty_ok.append(p.sum() == 0)
        else:
            frac.append(msk.mean())
            dice_defect.append(2 * np.logical_and(p, msk).sum() / (p.sum() + msk.sum() + 1e-6))
    print(f"\n[{label}]")
    print(f"  images with defects : {len(dice_defect)}  | defect area (mean % of image): {100*np.mean(frac):.2f}")
    print(f"  Dice on defect images: {np.mean(dice_defect):.4f}")
    if empty_ok:
        print(f"  empty images        : {len(empty_ok)}  | correctly predicted empty: {100*np.mean(empty_ok):.1f}%")


run(load(8, "unet_wafer_model.pth"), "small model (base 8)")
if os.path.exists("unet_wafer_model_big.pth"):
    run(load(64, "unet_wafer_model_big.pth"), "old big model (base 64)")
else:
    print("\nunet_wafer_model_big.pth not found, skipping the comparison.")