import argparse
import numpy as np
from pathlib import Path
from src.loader_numpy import load_split
from src.utils import accuracy, confusion_matrix, plot_confusion_matrix

class BernoulliNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing
        self.class_log_prior_ = None  # [C]
        self.feature_log_prob_ = None # [C,D] log P(x_d=1 | y=c)

    def binarize(self, X):
        return (X > 0.5).astype(np.int32)

    def fit(self, X, y):
        Xb = self.binarize(X)
        N, D = Xb.shape
        C = int(y.max()) + 1

        # class priors
        counts = np.bincount(y, minlength=C).astype(np.float64) + 1e-12
        self.class_log_prior_ = np.log(counts / counts.sum())

        # conditional Bernoulli parameters with Laplace smoothing
        self.feature_log_prob_ = np.zeros((C, D), dtype=np.float64)
        for c in range(C):
            Xc = Xb[y == c]
            on = Xc.sum(axis=0)  # [D]
            p_on = (on + self.alpha) / (Xc.shape[0] + 2*self.alpha)  # [D]
            self.feature_log_prob_[c] = np.log(p_on.clip(1e-9, 1-1e-9))

    def predict(self, X):
        Xb = self.binarize(X)
        N, D = Xb.shape
        C = self.feature_log_prob_.shape[0]
        log_p_on  = self.feature_log_prob_          # [C,D]
        log_p_off = np.log(1 - np.exp(log_p_on))    # [C,D]

        # log-likelihood per class: sum_d x_d*log p + (1-x_d)*log(1-p)
        ll = (Xb @ (log_p_on.T)) + ((1 - Xb) @ (log_p_off.T))  # [N,C]
        log_post = ll + self.class_log_prior_[None, :]
        return np.argmax(log_post, axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=str, required=True)
    ap.add_argument('--p_on_smoothing', type=float, default=1.0)
    args = ap.parse_args()

    (Xtr,ytr),(Xva,yva) = load_split(args.split, flatten=True)
    model = BernoulliNB(alpha=args.p_on_smoothing)
    model.fit(Xtr, ytr)
    y_pred = model.predict(Xva)
    acc = accuracy(yva, y_pred)
    print(f'Val accuracy (Naïve Bayes): {acc:.4f}')

    # save parameters for visualization
    outdir = Path('runs') / 'naive_bayes'
    outdir.mkdir(parents=True, exist_ok=True)
    np.save(outdir / 'probs.npy', np.exp(model.feature_log_prob_))
    cm = confusion_matrix(yva, y_pred, num_classes=10)
    from src.utils import plot_confusion_matrix
    plot_confusion_matrix(cm, save_path=outdir / 'fig_confusion_matrix.png')
    print(f'Saved outputs to {outdir}')

if __name__ == '__main__':
    main()
