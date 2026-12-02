"""
train_and_save.py — Run this ONCE locally to train the CNN on the waste
dataset in ../data, quantize the weights, and save them to model_weights.npz.

Expected layout:
    data/train/{Landfill,Recycle,Compost}/*.jpg
    data/test/{Landfill,Recycle,Compost}/*.jpg

Usage:
    python train_and_save.py
"""

import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from engine import Tensor
from layers import Conv2D, MaxPool2D, Flatten, Linear
from activation import relu
from model import CNN
from losses import cross_entropy, accuracy
from optimizers import Adam
from training import iterate_minibatches
from sklearn.cluster import KMeans

np.random.seed(42)

# --- Load waste dataset --------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CLASSES  = ["Landfill", "Recycle", "Compost"]  # must match LABELS in demo/webcam_demo.py
IMG_SIZE = 128                                  # must match preprocess() in demo/webcam_demo.py


def load_split(split_dir):
    """Returns (images uint8 (N, 3, IMG_SIZE, IMG_SIZE), labels int64 (N,))."""
    images, labels = [], []
    for label, cls in enumerate(CLASSES):
        cls_dir = os.path.join(split_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                print(f"  skipping unreadable image: {cls}/{fname}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            images.append(img.transpose(2, 0, 1))  # HWC -> CHW
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


print(f"Loading dataset from {DATA_DIR} ...")
train_X, train_y = load_split(os.path.join(DATA_DIR, "train"))
test_X,  test_y  = load_split(os.path.join(DATA_DIR, "test"))
print(f"  train: {train_X.shape}  test: {test_X.shape}")
print(f"  train class counts: {dict(zip(CLASSES, np.bincount(train_y, minlength=len(CLASSES))))}")

#TEST WITH MORE LAYERS
# --- Build model ---------------------------------------------------------
model = CNN(
    Conv2D(in_channels=3, out_channels=8, kernel_size=3, pad=1), relu,
    MaxPool2D(pool_size=2),          # IMG_SIZE -> IMG_SIZE/2
    Conv2D(in_channels=8, out_channels=16, kernel_size=3, pad=1), relu,
    MaxPool2D(pool_size=2),          # IMG_SIZE/2 -> IMG_SIZE/4
    Flatten(),
    Linear(in_features=16 * (IMG_SIZE // 4) ** 2, out_features=len(CLASSES)),
)

n_params = sum(p.data.size for p in model.parameters())
print(f"Total parameters: {n_params:,}")

# --- Training loop -------------------------------------------------------
EPOCHS      = 5
BATCH_SIZE  = 64
LR          = 0.001


optimizer = Adam(model.parameters(), lr=LR, )
best_test_acc = 0.0

for epoch in range(EPOCHS):
    epoch_losses, epoch_accs = [], []

    for xb, yb in iterate_minibatches(train_X, train_y, batch_size=BATCH_SIZE, shuffle=True, seed=epoch):
        optimizer.zero_grad()
        logits = model(Tensor(xb / 255.0))
        loss   = cross_entropy(logits, yb)
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.data.item())
        epoch_accs.append(accuracy(logits, yb))

    # Eval on test set every epoch (batched — full-set im2col would need several GB)
    correct = 0.0
    for xb, yb in iterate_minibatches(test_X, test_y, batch_size=64, shuffle=False):
        correct += accuracy(model(Tensor(xb / 255.0)), yb) * len(yb)
    test_acc = correct / len(test_y)
    best_test_acc = max(best_test_acc, test_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | "
          f"loss {np.mean(epoch_losses):.4f} | "
          f"train acc {np.mean(epoch_accs):.3f} | "
          f"test acc {test_acc:.3f}")

print(f"\nBest test accuracy: {best_test_acc:.3f}")

def quantize_model(model, k=16):

    for p in model.parameters():

        # Get Numpy weights
        weight = p.data

        # Flatten the weights
        original_shape = weight.shape
        flattened = weight.reshape(-1, 1)

        # Put the weights together (cluster)
        kmeans = KMeans(
            n_clusters=min(k, len(flattened)),
            random_state=0,
            n_init=10
        ).fit(flattened)

        # Replace each weight with centroid
        quantized = kmeans.cluster_centers_[kmeans.labels_]

        # Restore with original dimensions
        weight[...] = quantized.reshape(original_shape)

    return model
#Run function above and makes saved model smaller by saving the center value of every weight.
K = 16 #splits weights into 16 clusters

model = quantize_model(model, k=K)

print("Finished weight quantization.")

# --- Save weights --------------------------------------------------------
weights = {}
params = model.parameters()
for i, p in enumerate(params):
    weights[f"param_{i}"] = p.data

out_path = os.path.join(os.path.dirname(__file__), "model_weights.npz")
np.savez(out_path, **weights)
print(f"Weights saved → {out_path}  ({os.path.getsize(out_path) / 1024:.1f} KB)")
