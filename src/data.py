"""MNIST loading with NumPy only.

Both the from-scratch network and the PyTorch models use this module, so they
see identical data and identical train/validation splits. That is what makes
the comparison between them fair.
"""
from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np

# Statistics of the MNIST training set. Models normalise internally with these,
# so every model takes raw pixels in [0, 1] as input.
MEAN = 0.1307
STD = 0.3081

MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _download(name: str, data_dir: Path) -> Path:
    path = data_dir / name
    if path.exists():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for mirror in MIRRORS:
        tmp = path.with_suffix(".part")
        try:
            print(f"downloading {mirror}{name}")
            urllib.request.urlretrieve(mirror + name, tmp)
            tmp.replace(path)
            return path
        except OSError as err:  # try the next mirror
            errors.append(f"{mirror}: {err}")
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {name}:\n" + "\n".join(errors))


def _read_idx(path: Path) -> np.ndarray:
    """Parse the IDX format: a magic number, the dimension sizes, then raw bytes."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(val_size: int = 5000, seed: int = 0, data_dir: Path = DATA_DIR) -> dict:
    """Return {"train", "val", "test"}, each a tuple (images, labels).

    images: float32, shape (N, 28, 28), values in [0, 1]
    labels: int64, shape (N,)

    The validation set is carved out of the official training set with a fixed
    seed. The official test set is touched only once, for the final number.
    """
    arrays = {key: _read_idx(_download(name, data_dir)) for key, name in FILES.items()}
    # Divide in place: "x / 255" would allocate a second full-size float array.
    x_train = arrays["train_images"].astype(np.float32)
    x_train /= 255.0
    y_train = arrays["train_labels"].astype(np.int64)
    x_test = arrays["test_images"].astype(np.float32)
    x_test /= 255.0
    y_test = arrays["test_labels"].astype(np.int64)

    order = np.random.default_rng(seed).permutation(len(x_train))
    val_idx, train_idx = order[:val_size], order[val_size:]
    return {
        "train": (x_train[train_idx], y_train[train_idx]),
        "val": (x_train[val_idx], y_train[val_idx]),
        "test": (x_test, y_test),
    }


if __name__ == "__main__":
    for split, (x, y) in load_mnist().items():
        print(f"{split:>5}: x {x.shape} y {y.shape} classes {np.bincount(y).tolist()}")
