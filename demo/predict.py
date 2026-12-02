import cv2
import numpy as np
from model.engine import Tensor
from model.layers import Conv2D, MaxPool2D, Flatten, Linear
from model.activation import relu
from model.model import CNN

IMG_SIZE = 128
CLASSES = ["Landfill", "Recycle", "Compost"]

# same layers used in training
model = CNN(
    Conv2D(in_channels=3, out_channels=8, kernel_size=3, pad=1), relu,
    MaxPool2D(pool_size=2),          # IMG_SIZE -> IMG_SIZE/2
    Conv2D(in_channels=8, out_channels=16, kernel_size=3, pad=1), relu,
    MaxPool2D(pool_size=2),          # IMG_SIZE/2 -> IMG_SIZE/4
    Flatten(),
    Linear(in_features=16 * (IMG_SIZE // 4) ** 2, out_features=len(CLASSES)),
)

# load the trained weights into the model
weights = np.load("model/optimized_model_weights.npz")
params = model.parameters()

params[0].data = weights["param_0"] 
params[1].data = weights["param_1"]
params[2].data = weights["param_2"] 
params[3].data = weights["param_3"] 
params[4].data = weights["param_4"] 
params[5].data = weights["param_5"] 

def predict(image):
    x = np.array(cv2.split(image))   # split into R, G, B grids
    x = np.array([x])                # make it a group of 1 image: (3,128,128) -> (1,3,128,128)
    scores = model(Tensor(x)).data[0]
    probs = np.exp(scores) / np.sum(np.exp(scores))   # softmax
    return probs
