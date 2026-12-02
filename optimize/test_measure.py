import os
import numpy as np
from measure import accuracy, model_size, inference_time

if __name__ == "__main__":
    def dummy_predict(image):
        r = np.random.rand(3) # Assuming 3 classes
        return r/r.sum()  # Normalize to get probabilities

    X = np.random.rand(300, 64, 64, 3).astype(np.float32)  # 300 random images of size 64x64 with 3 channels
    y = np.random.randint(0, 3, 300)  # 300 random labels for the images

    def always_recycle(image):
        return np.array([0.0, 1.0, 0.0])  # always 100% Recycle, ignores the image

    y_all1 = np.ones(300, dtype=int)  # every true label is 1 (Recycle)

    print("Random Accuracy:", accuracy(dummy_predict, X, y))
    print("Perfect model:", accuracy(always_recycle, X, y_all1))
    print("Always-Recycle on random labels:", accuracy(always_recycle, X, y))

    w = np.random.rand(1000, 100).astype(np.float32)   # 100,000 weights
    np.savez("test_weights.npz", w=w)
    print("Size:", model_size("test_weights.npz"), "bytes")
    os.remove("test_weights.npz")

    w_pruned = w.copy()
    w_pruned[w_pruned < 0.5] = 0.0
    np.savez("test_weights_pruned.npz", w=w_pruned)
    print("Size (pruned):", model_size("test_weights_pruned.npz"), "bytes")
    os.remove("test_weights_pruned.npz")

    w_pruned_compressed = w_pruned.copy()
    np.savez_compressed("test_weights_pruned_compressed.npz", w=w_pruned_compressed)
    print("Size (pruned + compressed):", model_size("test_weights_pruned_compressed.npz"), "bytes")
    os.remove("test_weights_pruned_compressed.npz")

    t = inference_time(dummy_predict, X)
    print(f"Inference time: {t*1000:.4f} ms per image")
