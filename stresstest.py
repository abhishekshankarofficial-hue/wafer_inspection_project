import os
import cv2
import torch
import numpy as np
from train import UNet

def add_severe_degradations(image):
    # 1. Heavy Gaussian Noise (Simulating low-dose shot noise)
    noise = np.random.normal(0, 35, image.shape).astype(np.float32)
    noisy_img = np.clip(image + noise, 0, 255)
    
    # 2. Gaussian Blur (Simulating lens defocus / poor focus)
    blurred_img = cv2.GaussianBlur(noisy_img, (5, 5), 1.5)
    
    # 3. Severe Illumination Gradient (Simulating uneven lighting/shadows across the wafer)
    h, w = blurred_img.shape
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xv, yv = np.meshgrid(x, y)
    illumination = 1.0 + 0.4 * xv  # Strong directional lighting shift
    shaded_img = np.clip(blurred_img * illumination, 0, 255)
    
    return shaded_img.astype(np.uint8)

def evaluate_robustness():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load your trained model weights
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_wafer_model.pth", map_location=device))
    model.eval()
    
    image_dir = "dataset/images"
    mask_dir = "dataset/masks"
    
    # Test on a subset of 100 images for a robust stress sample
    filenames = sorted(os.listdir(image_dir))[:100]
    
    total_iou = 0
    total_dice = 0
    smooth = 1e-6
    
    print(f"Running stress test on {len(filenames)} images with heavy noise, blur, and lighting gradients...")
    
    with torch.no_grad():
        for img_name in filenames:
            mask_name = img_name.replace("wafer_", "mask_")
            
            img_path = os.path.join(image_dir, img_name)
            mask_path = os.path.join(mask_dir, mask_name)
            
            # Load original image and apply harsh degradations
            orig_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            degraded_image = add_severe_degradations(orig_image)
            
            # Normalize and format tensor -> Shape: (1, 1, 96, 96)
            img_tensor = torch.tensor(degraded_image.astype(np.float32) / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Load ground truth mask
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask_tensor = torch.tensor((mask > 127).astype(np.float32), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Predict
            output = model(img_tensor)
            pred_mask = (output > 0.5).float()
            
            # Compute IoU and Dice for this sample
            intersection = (pred_mask * mask_tensor).sum().item()
            union = pred_mask.sum().item() + mask_tensor.sum().item() - intersection
            
            iou = (intersection + smooth) / (union + smooth)
            dice = (2.0 * intersection + smooth) / (pred_mask.sum().item() + mask_tensor.sum().item() + smooth)
            
            total_iou += iou
            total_dice += dice
            
    mean_iou = total_iou / len(filenames)
    mean_dice = total_dice / len(filenames)
    
    print("\n--- Stress Test Evaluation Summary ---")
    print(f"Degraded Mean IoU: {mean_iou:.4f}")
    print(f"Degraded Mean Dice Coefficient (F1-Score): {mean_dice:.4f}")

if __name__ == "__main__":
    evaluate_robustness()
    