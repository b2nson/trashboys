import gzip
import os
import struct
import urllib.request
import numpy as np
import matplotlib.pyplot as plt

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

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
