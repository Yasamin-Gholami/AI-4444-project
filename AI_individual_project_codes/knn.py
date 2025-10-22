import argparse, math
import numpy as np
from src.loader_numpy import load_split
from src.utils import accuracy, confusion_matrix, plot_confusion_matrix
from pathlib import Path
from tqdm import tqdm

class KNN:
    def __init__(self, X_train, y_train):
        self.X = X_train  # [N, D] in [0,1]
        self.y = y_train  # [N]

    def predict(self, X, k=3, batch=256):
        N = X.shape[0]
        preds = np.zeros(N, dtype=np.int64)
        for i in tqdm(range(0, N, batch), desc=f'KNN k={k}'):
            xb = X[i:i+batch]  # [B, D]
            # Efficient L2 distances: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
            aa = np.sum(xb**2, axis=1, keepdims=True)         # [B,1]
            bb = np.sum(self.X**2, axis=1, keepdims=True).T   # [1,Ntr]
            ab = xb @ self.X.T                                 # [B,Ntr]
            d2 = aa + bb - 2*ab                                # [B,Ntr]
            idx = np.argpartition(d2, kth=k-1, axis=1)[:, :k]  # [B,k] (unsorted top-k)
            topk_labels = self.y[idx]                          # [B,k]
            # majority vote (break ties by smallest label for determinism)
            for j in range(topk_labels.shape[0]):
                counts = np.bincount(topk_labels[j], minlength=10)
                preds[i+j] = np.argmax(counts)
        return preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, required=True)
    ap.add_argument('--k', type=int, default=3, choices=[1,3,5,7,9])
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()

    (Xtr,ytr),(Xva,yva) = load_split(args.split, flatten=True)
    knn = KNN(Xtr, ytr)
    y_pred = knn.predict(Xva, k=args.k, batch=args.batch)
    acc = accuracy(yva, y_pred)
    print(f'Val accuracy (k={args.k}): {acc:.4f}')

    cm = confusion_matrix(yva, y_pred, num_classes=10)
    outdir = Path('runs') / 'knn'
    outdir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, save_path=outdir / 'fig_confusion_matrix.png')
    np.save(outdir / 'y_pred.npy', y_pred)
    print(f'Saved outputs to {outdir}')

if __name__ == '__main__':
    main()
