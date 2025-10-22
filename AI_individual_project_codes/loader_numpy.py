import numpy as np
from src.utils import imread_gray, load_json
from tqdm import tqdm

def load_split(split_dir, flatten=True):
    train_meta = load_json(f'{split_dir}/train.json')
    val_meta   = load_json(f'{split_dir}/val.json')
    Xtr, ytr = load_pairs(train_meta['pairs'], flatten=flatten)
    Xva, yva = load_pairs(val_meta['pairs'], flatten=flatten)
    return (Xtr, ytr), (Xva, yva)

def load_pairs(pairs, flatten=True):
    X_list, y_list = [], []
    for path, label in tqdm(pairs, desc='Loading'):
        arr = imread_gray(path)  # [H,W] in [0,1]
        if flatten:
            arr = arr.reshape(-1)  # 784
        X_list.append(arr.astype(np.float32))
        y_list.append(int(label))
    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return X, y
