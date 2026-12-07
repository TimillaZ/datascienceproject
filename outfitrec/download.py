"""Download the Polyvore-U (tuples_630) split files and ResNet-34 item features.

Source: https://huggingface.co/datasets/lzcn/outfit-datasets (processed by Zhi Lu,
from Lu et al., CVPR 2019). We download only what we need (~1.8 GB); the raw item
images (8.7 GB LMDB) are skipped unless --images is passed.

    python -m outfitrec.download
"""

import argparse

from huggingface_hub import snapshot_download

from .data import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", action="store_true", help="also download the 8.7 GB item-image LMDB")
    args = parser.parse_args()

    patterns = [
        "polyvore-u/original/tuples_630/*",
        "polyvore-u/features/resnet34/data.mdb",
    ]
    if args.images:
        patterns.append("polyvore-u/features/images/data.mdb")

    snapshot_download(
        repo_id="lzcn/outfit-datasets",
        repo_type="dataset",
        local_dir=str(DATA_DIR),
        allow_patterns=patterns,
    )
    print(f"Downloaded to {DATA_DIR}")


if __name__ == "__main__":
    main()
