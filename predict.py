import torch
import cv2
import os
import numpy as np
from train import UNet

def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model architecture and weights
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load("unet_wafer_model.pth"))
    model.eval()
    
    image_dir = "dataset/images"
    mask_dir = "dataset/masks"
    os.makedirs("output_results", exist_ok=True)
    
    filenames = sorted(os.listdir(image_dir))[:5] # Test first 5 images
    
    print("Running inference on sample 96x96 SEM images...")
    with torch.no_grad():
        for i, name in enumerate(filenames):
            img_path = os.path.join(image_dir, name)
            mask_path = os.path.join(mask_dir, name.replace("wafer_", "mask_"))
            
            raw_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Normalize and prepare tensor
            norm_img = raw_img.astype(np.float32) / 255.0
            tensor_img = torch.tensor(norm_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Prediction
            output = model(tensor_img)
            pred_mask = output.squeeze().cpu().numpy()
            
            # Scale prediction for visualization
            pred_vis = (pred_mask * 255).astype(np.uint8)
            
            # Combine side-by-side: [Original SEM | Ground Truth Mask | Predicted Heatmap]
            combined = np.hstack([raw_img, true_mask, pred_vis])
            out_path = f"output_results/result_{i+1}.png"
            cv2.imwrite(out_path, combined)
            
            print(f"[{name}] Max Prediction Probability: {pred_mask.max():.4f} | Saved to {out_path}")

    print("\nInference complete! Check the 'output_results/' folder to inspect the visual comparisons.")

if __name__ == "__main__":
    run_inference()