import argparse, numpy as np
from pathlib import Path
from src.utils import plot_confusion_matrix

def save_grid(images, out_path, nrow=10):
    import math
    import matplotlib.pyplot as plt
    C, H, W = images.shape
    ncol = math.ceil(C / nrow)
    fig = plt.figure()
    for i in range(C):
        ax = plt.subplot(ncol, nrow, i+1)
        ax.imshow(images[i])
        ax.axis('off')
        ax.set_title(str(i))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--linear_weights', type=str, default=None, help='Path to W.npy of shape [10,784]')
    ap.add_argument('--nb_probs', type=str, default=None, help='Path to probs.npy of shape [10,784] with P(x=1|y)')
    args = ap.parse_args()

    Path('runs/visuals').mkdir(parents=True, exist_ok=True)

    if args.linear_weights:
        W = np.load(args.linear_weights)  # [10,784]
        imgs = W.reshape(10,28,28)
        save_grid(imgs, 'runs/visuals/linear_W.png')

    if args.nb_probs:
        P = np.load(args.nb_probs)  # [10,784]
        imgs = P.reshape(10,28,28)
        save_grid(imgs, 'runs/visuals/nb_probs.png')

if __name__ == '__main__':
    main()
