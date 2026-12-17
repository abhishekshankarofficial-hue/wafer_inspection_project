import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from dataset_loader import WaferDataset
from train import UNet, FocalDiceLoss
from tiling import IMG, TILE, MARGIN, STRIDE

BASE = 8
EPOCHS = 100
SAMPLES_PER_EPOCH = 2000
BATCH = 16


class TileDataset(Dataset):
    def __init__(self):
        self.ds = WaferDataset(augment=True)

    def __len__(self):
        return SAMPLES_PER_EPOCH

    def __getitem__(self, i):
        img, msk = self.ds[random.randrange(len(self.ds))]
        img, msk = img.numpy()[0], msk.numpy()[0]
        ys, xs = np.nonzero(msk)
        if len(ys) and random.random() < 0.5:        # half the tiles are centred on a defect
            k = random.randrange(len(ys))
            cy = int(np.clip(ys[k] - random.randrange(STRIDE), 0, IMG - STRIDE))
            cx = int(np.clip(xs[k] - random.randrange(STRIDE), 0, IMG - STRIDE))
        else:
            cy = random.randrange(IMG - STRIDE + 1)
            cx = random.randrange(IMG - STRIDE + 1)
        p = np.pad(img, MARGIN, mode="edge")
        tile = p[cy:cy + TILE, cx:cx + TILE]
        target = msk[cy:cy + STRIDE, cx:cx + STRIDE]
        return torch.tensor(tile.copy())[None], torch.tensor(target.copy())[None]


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(TileDataset(), batch_size=BATCH, shuffle=False, num_workers=0)
    model = UNet(base=BASE).to(dev)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    crit = FocalDiceLoss(alpha=0.85, gamma=2.0)
    opt = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x)[:, :, MARGIN:TILE - MARGIN, MARGIN:TILE - MARGIN].contiguous()
            loss = crit(out, y.contiguous())
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"Epoch [{epoch + 1}/{EPOCHS}] | Loss: {total / len(loader):.4f}")

    torch.save(model.state_dict(), "unet_wafer_tile_model.pth")
    print("Saved unet_wafer_tile_model.pth")


if __name__ == "__main__":
    main()