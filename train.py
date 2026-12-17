import torch
import torch.nn as nn
import torch.optim as optim
from dataset_loader import get_dataloader

BASE = 16   # 8 -> ~29K params. Use 4 for a plain ESP32 without PSRAM, 16 if RAM allows.


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, base=BASE):
        super(UNet, self).__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self.enc1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c2, c1)
        self.final_conv = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        return torch.sigmoid(self.final_conv(d1))


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=2.0, smooth=1e-6):
        super(FocalDiceLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)
        bce = nn.functional.binary_cross_entropy(inputs_flat, targets_flat, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = (self.alpha * (1 - pt) ** self.gamma * bce).mean()

        intersection = (inputs_flat * targets_flat).sum()
        dice_loss = 1 - (2.0 * intersection + self.smooth) / (inputs_flat.sum() + targets_flat.sum() + self.smooth)
        return focal_loss + dice_loss


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataloader = get_dataloader(batch_size=8)
    model = UNet(in_channels=1, out_channels=1).to(device)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    criterion = FocalDiceLoss(alpha=0.85, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 100
    print("Starting Standard Robust Training...")

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}] | Loss: {epoch_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), "unet_wafer_model.pth")
    print("Training complete! Model saved to unet_wafer_model.pth")


if __name__ == "__main__":
    train_model()