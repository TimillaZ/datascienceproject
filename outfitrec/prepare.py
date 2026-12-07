"""Convert the ResNet-34 feature LMDB into one numpy array per category.

The LMDB (from lzcn/outfit-datasets) maps an item's image file name to 512 float32
values (ResNet-34 global-average-pooled features, ImageNet weights). We look up every
item listed in items.json and save data/processed/resnet34_{top,bottom,shoe}.npy so
later stages can load all features in about a second.

    python -m outfitrec.prepare
"""

import json

import lmdb
import numpy as np

from .data import CATS, FEAT_DIM, LMDB_DIR, PROC_DIR, SPLIT_DIR


def main():
    with open(SPLIT_DIR / "items.json") as f:
        items = json.load(f)  # three lists of image file names: tops, bottoms, shoes
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(LMDB_DIR), readonly=True, lock=False, readahead=False)
    with env.begin() as txn:
        for cat, names in zip(CATS, items):
            arr = np.empty((len(names), FEAT_DIM), dtype=np.float32)
            for i, name in enumerate(names):
                buf = txn.get(name.encode())
                if buf is None:
                    raise KeyError(f"no feature for {cat} item {i} ({name})")
                arr[i] = np.frombuffer(buf, dtype=np.float32)
            np.save(PROC_DIR / f"resnet34_{cat}.npy", arr)
            print(f"{cat:6s}: {arr.shape[0]:6d} items -> {PROC_DIR / f'resnet34_{cat}.npy'}")
    env.close()


if __name__ == "__main__":
    main()
