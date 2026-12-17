import torch
import cv2
import os
import numpy as np
from train import UNet

THRESHOLDS = [0.1, 0.3, 0.5]


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_wafer_model.pth", map_location=device, weights_only=True))
    model.eval()
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    image_dir = "dataset/images"
    mask_dir = "dataset/masks"
    filenames = sorted(os.listdir(image_dir))

    ious = {t: [] for t in THRESHOLDS}
    dices = {t: [] for t in THRESHOLDS}

    print(f"Evaluating model across {len(filenames)} images...")

    with torch.no_grad():
        for name in filenames:
            image = cv2.imread(os.path.join(image_dir, name), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            true_mask = cv2.imread(os.path.join(mask_dir, name.replace("wafer_", "mask_")), cv2.IMREAD_GRAYSCALE)
            true_binary = (true_mask > 127).astype(np.uint8)

            tensor_img = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            pred_mask = model(tensor_img).squeeze().cpu().numpy()

            for t in THRESHOLDS:
                pred_binary = (pred_mask > t).astype(np.uint8)
                inter = np.logical_and(pred_binary, true_binary).sum()
                union = np.logical_or(pred_binary, true_binary).sum()

                if union == 0:
                    iou = dice = 1.0
                else:
                    iou = inter / (union + 1e-6)
                    dice = (2 * inter) / (pred_binary.sum() + true_binary.sum() + 1e-6)

                ious[t].append(iou)
                dices[t].append(dice)

    print("\n--- Evaluation Summary (on training data, not held-out) ---")
    for t in THRESHOLDS:
        print(f"threshold {t:.1f} | Mean IoU: {np.mean(ious[t]):.4f} | Mean Dice: {np.mean(dices[t]):.4f}")


if __name__ == "__main__":
    evaluate_model()