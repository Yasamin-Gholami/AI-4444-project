import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from src.loader_numpy import load_split
from src.utils import confusion_matrix, plot_confusion_matrix, accuracy, set_seed

# --------------------- Define MLP ---------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.model(x)

# --------------------- Main ---------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)

    # --- Load data ---
    (Xtr, ytr), (Xva, yva) = load_split(args.split, flatten=True)
    Xtr = torch.tensor(Xtr, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    Xva = torch.tensor(Xva, dtype=torch.float32)
    yva = torch.tensor(yva, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xva, yva), batch_size=512, shuffle=False)

    # --- Define model ---
    model = MLP()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    # --- Train ---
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

    # --- Save results ---
    outdir = Path('runs') / 'mlp'
    outdir.mkdir(parents=True, exist_ok=True)

    # Save weights and confusion matrix
    torch.save(model.state_dict(), outdir / 'model.pth')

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
