import os
import cv2
import torch
import numpy as np
from train import UNet  # Imports your architecture

def calculate_metrics(pred_mask, true_mask, smooth=1e-6):
    # Binarize masks
    pred = (pred_mask > 127).astype(np.float32)
    true = (true_mask > 127).astype(np.float32)
    
    intersection = (pred * true).sum()
    union = pred.sum() + true.sum() - intersection
    
    # IoU and Dice calculation
    iou = (intersection + smooth) / (union + smooth)
    dice = (2.0 * intersection + smooth) / (pred.sum() + true.sum() + smooth)
    return iou, dice

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load trained model
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_wafer_model.pth", map_location=device))
    model.eval()
    
    image_dir = "dataset/images" # Or a dedicated test folder
    mask_dir = "dataset/masks"
    
    filenames = sorted(os.listdir(image_dir))[:20] # Test on a subset of 20 images
    
    total_iou = 0.0
    total_dice = 0.0
    count = 0
    
    print("Running validation on unseen images...")
    with torch.no_grad():
        for img_name in filenames:
            img_path = os.path.join(image_dir, img_name)
            mask_name = img_name.replace("wafer_", "mask_")
            mask_path = os.path.join(mask_dir, mask_name)
            
            if not os.path.exists(mask_path):
                continue
                
            # Load and preprocess
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            image_resized = cv2.resize(image, (96, 96))
            image_tensor = torch.tensor(image_resized, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Predict
            output = model(image_tensor)
            pred_mask = (output > 0.5).float().cpu().numpy()[0, 0] * 255
            pred_mask_resized = cv2.resize(pred_mask, (true_mask.shape[1], true_mask.shape[0]))
            
            # Calculate metrics
            iou, dice = calculate_metrics(pred_mask_resized, true_mask)
            total_iou += iou
            total_dice += dice
            count += 1
            
    print("\n--- Validation Results ---")
    print(f"Mean IoU: {total_iou / count:.4f}")
    print(f"Mean Dice Coefficient: {total_dice / count:.4f}")

if __name__ == "__main__":
    evaluate_model()