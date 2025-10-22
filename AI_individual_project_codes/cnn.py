import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from src.loader_numpy import load_split
from src.utils import confusion_matrix, plot_confusion_matrix, accuracy, set_seed

# ---------------- CNN Definition ----------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)   # 7x7
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.fc_layers(self.conv_layers(x))

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)

    # --- Load data ---
    (Xtr, ytr), (Xva, yva) = load_split(args.split, flatten=False)
    # reshape for CNN: (N, 1, 28, 28)
    Xtr = torch.tensor(Xtr[:, None, :, :], dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    Xva = torch.tensor(Xva[:, None, :, :], dtype=torch.float32)
    yva = torch.tensor(yva, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=512, shuffle=False)

    # --- Model, Loss, Optimizer ---
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # --- Training Loop ---
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        total_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch:3d} | loss={total_loss:.4f} | val_acc={val_acc:.4f}")

    # --- Save outputs ---
    outdir = Path('runs') / 'cnn'
    outdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), outdir / 'model.pth')

    # Confusion Matrix
    model.eval()
    y_pred = []
    with torch.no_grad():
        for xb, _ in val_loader:
            preds = model(xb).argmax(dim=1)
            y_pred.extend(preds.cpu().numpy())
    y_pred = np.array(y_pred)

    cm = confusion_matrix(yva.numpy(), y_pred, num_classes=10)
    plot_confusion_matrix(cm, save_path=outdir / 'fig_confusion_matrix.png')

    acc = accuracy(yva.numpy(), y_pred)
    print(f"Final Validation Accuracy: {acc:.4f}")
    print(f"Saved results to {outdir}")

if __name__ == '__main__':
    main()
