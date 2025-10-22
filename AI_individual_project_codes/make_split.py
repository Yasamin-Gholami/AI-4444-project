import argparse, random
from pathlib import Path
from src.utils import save_json, set_seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', type=str, required=True, help='Path with class subfolders 0..9')
    ap.add_argument('--out_dir', type=str, required=True, help='Where to write split JSONs')
    ap.add_argument('--train_frac', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    data_root = Path(args.data_root)
    train, val = [], []
    for cls in sorted([d for d in data_root.iterdir() if d.is_dir()]):
        label = int(cls.name)
        files = sorted([p for p in cls.glob('*') if p.is_file()])
        random.shuffle(files)
        n_train = int(len(files) * args.train_frac)
        train += [(str(p), label) for p in files[:n_train]]
        val   += [(str(p), label) for p in files[n_train:]]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json({'pairs': train}, out / 'train.json')
    save_json({'pairs': val}, out / 'val.json')
    print(f'Wrote {len(train)} train and {len(val)} val pairs to {out}')

if __name__ == '__main__':
    main()
