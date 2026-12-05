import gzip
import os
import struct
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

#NEED TO CHANGE TO CURRENT DATASET
MNIST_URLS = {
    "train_images": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
    "train_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
    "test_images": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
    "test_labels": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
}


def _read_idx_images(path_gz):
    with gzip.open(path_gz, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        buf = f.read(n * rows * cols)
        data = np.frombuffer(buf, dtype=np.uint8).reshape(n, 1, rows, cols)
    return data.astype(np.float64)


def _read_idx_labels(path_gz):
    with gzip.open(path_gz, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        buf = f.read(n)
        labels = np.frombuffer(buf, dtype=np.uint8)
    return labels.astype(np.int64)


def iterate_minibatches(X, y, batch_size=32, shuffle=True, seed=None):
    """
    Yields (X_batch, y_batch) pairs covering the full dataset once.

    Equivalent in spirit to ann-foundation's simple `for x, y_true in data`
    loop, but for datasets too large to process as a single batch.
    """
    n = X.shape[0]
    indices = np.arange(n)
    if shuffle:
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)

    for start in range(0, n, batch_size):
        batch_idx = indices[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]

