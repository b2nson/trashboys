import numpy as np
from engine import Tensor, conv2d, max_pool2d

class Layer:

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def __call__(self, x):
        raise NotImplementedError

class Conv2D(Layer):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, pad=0, bias=True):
        self.stride = stride
        self.pad = pad
        fan_in = in_channels * kernel_size * kernel_size
        limit = np.sqrt(6.0 / (fan_in + out_channels * kernel_size * kernel_size))
        w_data = np.random.uniform(-limit, limit, size=(out_channels, in_channels, kernel_size, kernel_size))
        self.weight = Tensor(w_data)
        self.bias = Tensor(np.zeros(out_channels)) if bias else None

    def __call__(self, x):
        return conv2d(x, self.weight, self.bias, stride=self.stride, pad=self.pad)

    def parameters(self):
        return [self.weight] + ([self.bias] if self.bias is not None else [])

    def __repr__(self):
        return f"Conv2D(weight={self.weight.shape}, stride={self.stride}, pad={self.pad})"


class MaxPool2D(Layer):

    def __init__(self, pool_size=2, stride=None):
        self.pool_size = pool_size
        self.stride = stride if stride is not None else pool_size

    def __call__(self, x):
        return max_pool2d(x, pool_size=self.pool_size, stride=self.stride)

    def parameters(self):
        return []

    def __repr__(self):
        return f"MaxPool2D(pool_size={self.pool_size}, stride={self.stride})"


class Linear(Layer):

    def __init__(self, in_features, out_features, bias=True):
        limit = np.sqrt(6.0 / (in_features + out_features))
        w_data = np.random.uniform(-limit, limit, size=(in_features, out_features))
        self.weight = Tensor(w_data)
        self.bias = Tensor(np.zeros(out_features)) if bias else None

    def __call__(self, x):
        out = x.matmul(self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out

    def parameters(self):
        return [self.weight] + ([self.bias] if self.bias is not None else [])

    def __repr__(self):
        return f"Linear(in={self.weight.shape[0]}, out={self.weight.shape[1]})"


class Flatten(Layer):

    def __call__(self, x):
        n = x.shape[0]
        flat_size = int(np.prod(x.shape[1:]))
        return x.reshape(n, flat_size)

    def parameters(self):
        return []

    def __repr__(self):
        return "Flatten()"
