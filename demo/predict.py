import cv2
import numpy as np
from model.engine import Tensor
from model.layers import Conv2D, MaxPool2D, Flatten, Linear
from model.activation import relu
from model.model import CNN

# same layers used in training
model = CNN(
    Conv2D(3, 8, kernel_size=3, pad=1), relu,
    MaxPool2D(2),
    Conv2D(8, 16, kernel_size=3, pad=1), relu,
    MaxPool2D(2),
    Flatten(),
    Linear(16 * 32 * 32, 3),
)

# load the trained weights into the model
weights = np.load("model/model_weights.npz")
params = model.parameters()
for i in range(len(params)):
    params[i].data = weights["param_" + str(i)]

def predict(image):
    x = np.array(cv2.split(image))   # split into R, G, B grids
    x = np.array([x])                # batch of 1 image
    scores = model(Tensor(x)).data[0]
    probs = np.exp(scores) / np.sum(np.exp(scores))   # softmax
    return probs
