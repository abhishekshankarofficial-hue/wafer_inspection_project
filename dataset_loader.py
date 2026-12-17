import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from scope import scope_names, train_names, test_names


class WaferDataset(Dataset):
    def __init__(self, image_dir="dataset/images", mask_dir="dataset/masks", augment=True, split="train"):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        pick = {"train": train_names, "test": test_names, "all": scope_names}[split]
        self.filenames = pick(image_dir)
        self.augment = augment

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_name = self.filenames[idx]
        mask_name = img_name.replace("wafer_", "mask_")

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Mirror exact stress test conditions during training
        if self.augment:
            # 1. Heavy Gaussian Noise (matching stress test sigma up to 35)
            noise = np.random.normal(0, np.random.uniform(10, 35), image.shape).astype(np.float32)
            image = np.clip(image + noise, 0, 255)

            # 2. Gaussian Blur
            if np.random.rand() > 0.3:
                image = cv2.GaussianBlur(image, (5, 5), 1.5)

            # 3. Directional Illumination Gradient
            if np.random.rand() > 0.3:
                h, w = image.shape
                x = np.linspace(-1, 1, w)
                y = np.linspace(-1, 1, h)
                xv, yv = np.meshgrid(x, y)
                illumination = 1.0 + 0.4 * xv
                image = np.clip(image * illumination, 0, 255)

        image = image / 255.0
        mask = (mask > 127).astype(np.float32)

        image_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image_tensor, mask_tensor


def get_dataloader(batch_size=8):
    dataset = WaferDataset(augment=True, split="train")
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)