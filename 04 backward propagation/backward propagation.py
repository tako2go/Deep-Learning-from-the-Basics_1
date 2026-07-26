import numpy as np
import matplotlib.pyplot as plt

#5.4 単純なレイヤの実装
#5.4.1 乗算レイヤの実装
class MulLayer:
    def __init__(self):
        self.x = None
        self.y = None

    def forward(self, x, y):
        self.x = x
        self.y = y
        out = x*y
        return out
    
    def backward(self, dout):
        dx = self.y * dout
        dy = self.x * dout
        return dx, dy

apple = 100
apple_num = 2
tax = 1.1

#layer
mul_apple_layer = MulLayer()
mul_tax_layer = MulLayer()

# #foward
# apple_price = mul_apple_layer.forward(apple, apple_num)
# price = mul_tax_layer.forward(apple_price, tax)


# #backward
# dprice = 1
# dapple_price, dtax = mul_tax_layer.backward(dprice)
# dapple, dapple_num = mul_apple_layer.backward(dapple_price)

# print(price)
# print(dapple, dapple_num, dtax)

#5.4.2 加算レイヤの実装
# class AddLayer:
#     def __init__(self):
#         pass

#     def forward(self, x, y):
#         out = x + y
#         return out

#     def backward(self, dout):
#         dx = dout * 1
#         dy = dout * 1
#         return dx, dy

# apple = 100
# apple_num = 2
# orange = 150
# orange_num = 3
# tax = 1.1

# #layer
# mul_apple_layer = MulLayer()
# mul_orange_layer = MulLayer()
# add_apple_orange_layer = AddLayer()
# mul_tax_layer = MulLayer()

# #forward
# apple_price = mul_apple_layer.forward(apple, apple_num)
# orange_price = mul_orange_layer.forward(orange, orange_num)
# all_price = add_apple_orange_layer.forward(apple_price, orange_price)
# price = mul_tax_layer.forward(all_price, tax)

# #backward
# dprice = 1
# dall_price, dtax = mul_tax_layer.backward(dprice)
# dapple_price, dorange_price = add_apple_orange_layer.backward(dall_price)
# dapple, dapple_num = mul_apple_layer.backward(dapple_price)
# dorange, dorange_num = mul_orange_layer.backward(dorange_price)

# print(price)
# print(dapple_num, dapple, dorange, dorange_num, dtax)

#5.5 活性化関数のレイヤ実装
#5.5.1 ReLUレイヤ
#ReLU関数:y = x(x > 0) or 0(x <= 0)

class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):#xはNumpy配列
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx

class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * self.out * (1 - self.out)
        return dx

#5.6 Affline/Softmaxレイヤの実装
#5.6.1
# X_dot_W = np.array([[0, 0, 0], [10, 10, 10]])
# B = np.array([1, 2, 3])
# # print(X_dot_W)
# # print(X_dot_W + B)
# dY = np.array([[1, 2, 3], [4, 5, 6]])
# print(dY)
# dB = np.sum(dY, axis=0)
# print(dB)


import sys
from pathlib import Path
# 現在のファイルの親の親を追加
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.functions import softmax, cross_entropy_error

class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        out = np.dot(x, self.W) + self.b
        return out

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)
        return dx

#5.6.3 Softmax-with-Lossレイヤ
class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    def backward(self, dout = 1):
        batch_size = self.t.shape[0]
        dx = (self.y - self.t) / batch_size
        return dx

#5.7 誤差伝播法の実装
#5.7.1 ニューラルネットワークの学習の全体図
from common.gradient import numerical_gradient
from collections import OrderedDict#要素の挿入された順番を記憶するディクショナリ

class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size,
                 weight_init_std = 0.01):
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])

        self.lastLayers = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.lastLayers.forward(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1: t = np.argmax(t, axis=1)
        accuracy = np.sum(y==t) / float(x.shape[0])
        return accuracy

    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads

    def gradient(self, x, t):
        #forward
        self.loss(x, t)

        #backward
        dout = 1
        dout = self.lastLayers.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'] = self.layers['Affine1'].dW
        grads['b1'] = self.layers['Affine1'].db
        grads['W2'] = self.layers['Affine2'].dW
        grads['b2'] = self.layers['Affine2'].db

        return grads

#5.7.3 誤差逆伝播法の勾配確認
# from dataset.mnist import load_mnist
# import time
# (X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

# X_batch = X_train[:3]
# t_batch = t_train[:3]

# nowtime = time.time()
# grad_numerical = network.numerical_gradient(X_batch, t_batch)
# print(time.time() - nowtime)
# nowtime = time.time()
# grad_backprop = network.gradient(X_batch, t_batch)
# print(time.time() - nowtime)

# # print(grad_numerical['b1'].shape)
# # print(grad_backprop['b1'].shape)

# for key in grad_numerical.keys():
#     diff = np.average(np.abs(grad_backprop[key] - grad_numerical[key]))
#     print(key + ":" + str(diff))

#5.7.4 誤差伝播法を使った学習
from dataset.mnist import load_mnist
(X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

iter_num = 10000
train_size = X_train.shape[0]
batch_size = 100
learning_rate = 0.1

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size/batch_size, 1)

for i in range(1):
    batch_mask = np.random.choice(train_size, batch_size)
    X_batch = X_train[batch_mask]
    t_batch = t_train[batch_mask]

    grad = network.gradient(X_batch, t_batch)

    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= grad[key] * learning_rate

    loss = network.loss(X_batch, t_batch)
import numpy as np
import matplotlib.pyplot as plt

#5.4 単純なレイヤの実装
#5.4.1 乗算レイヤの実装
class MulLayer:
    def __init__(self):
        self.x = None
        self.y = None

    def forward(self, x, y):
        self.x = x
        self.y = y
        out = x*y
        return out
    
    def backward(self, dout):
        dx = self.y * dout
        dy = self.x * dout
        return dx, dy

apple = 100
apple_num = 2
tax = 1.1

#layer
mul_apple_layer = MulLayer()
mul_tax_layer = MulLayer()

# #foward
# apple_price = mul_apple_layer.forward(apple, apple_num)
# price = mul_tax_layer.forward(apple_price, tax)


# #backward
# dprice = 1
# dapple_price, dtax = mul_tax_layer.backward(dprice)
# dapple, dapple_num = mul_apple_layer.backward(dapple_price)

# print(price)
# print(dapple, dapple_num, dtax)

#5.4.2 加算レイヤの実装
# class AddLayer:
#     def __init__(self):
#         pass

#     def forward(self, x, y):
#         out = x + y
#         return out

#     def backward(self, dout):
#         dx = dout * 1
#         dy = dout * 1
#         return dx, dy

# apple = 100
# apple_num = 2
# orange = 150
# orange_num = 3
# tax = 1.1

# #layer
# mul_apple_layer = MulLayer()
# mul_orange_layer = MulLayer()
# add_apple_orange_layer = AddLayer()
# mul_tax_layer = MulLayer()

# #forward
# apple_price = mul_apple_layer.forward(apple, apple_num)
# orange_price = mul_orange_layer.forward(orange, orange_num)
# all_price = add_apple_orange_layer.forward(apple_price, orange_price)
# price = mul_tax_layer.forward(all_price, tax)

# #backward
# dprice = 1
# dall_price, dtax = mul_tax_layer.backward(dprice)
# dapple_price, dorange_price = add_apple_orange_layer.backward(dall_price)
# dapple, dapple_num = mul_apple_layer.backward(dapple_price)
# dorange, dorange_num = mul_orange_layer.backward(dorange_price)

# print(price)
# print(dapple_num, dapple, dorange, dorange_num, dtax)

#5.5 活性化関数のレイヤ実装
#5.5.1 ReLUレイヤ
#ReLU関数:y = x(x > 0) or 0(x <= 0)

class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):#xはNumpy配列
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout
        return dx

class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * self.out * (1 - self.out)
        return dx

#5.6 Affline/Softmaxレイヤの実装
#5.6.1
# X_dot_W = np.array([[0, 0, 0], [10, 10, 10]])
# B = np.array([1, 2, 3])
# # print(X_dot_W)
# # print(X_dot_W + B)
# dY = np.array([[1, 2, 3], [4, 5, 6]])
# print(dY)
# dB = np.sum(dY, axis=0)
# print(dB)


import sys
from pathlib import Path
# 現在のファイルの親の親を追加
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.functions import softmax, cross_entropy_error

class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        out = np.dot(x, self.W) + self.b
        return out

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)
        return dx

#5.6.3 Softmax-with-Lossレイヤ
class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)
        return self.loss

    def backward(self, dout = 1):
        batch_size = self.t.shape[0]
        dx = (self.y - self.t) / batch_size
        return dx

#5.7 誤差伝播法の実装
#5.7.1 ニューラルネットワークの学習の全体図
from common.gradient import numerical_gradient
from collections import OrderedDict#要素の挿入された順番を記憶するディクショナリ

class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size,
                 weight_init_std = 0.01):
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

        self.layers = OrderedDict()
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])

        self.lastLayers = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x)
        return self.lastLayers.forward(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1: t = np.argmax(t, axis=1)

        accuracy = np.sum(y==t) / float(x.shape[0])
        return accuracy

    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads

    def gradient(self, x, t):
        #forward
        self.loss(x, t)

        #backward
        dout = 1
        dout = self.lastLayers.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'] = self.layers['Affine1'].dW
        grads['b1'] = self.layers['Affine1'].db
        grads['W2'] = self.layers['Affine2'].dW
        grads['b2'] = self.layers['Affine2'].db

        return grads

#5.7.3 誤差逆伝播法の勾配確認
# from dataset.mnist import load_mnist
# import time
# (X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

# X_batch = X_train[:3]
# t_batch = t_train[:3]

# nowtime = time.time()
# grad_numerical = network.numerical_gradient(X_batch, t_batch)
# print(time.time() - nowtime)
# nowtime = time.time()
# grad_backprop = network.gradient(X_batch, t_batch)
# print(time.time() - nowtime)

# # print(grad_numerical['b1'].shape)
# # print(grad_backprop['b1'].shape)

# for key in grad_numerical.keys():
#     diff = np.average(np.abs(grad_backprop[key] - grad_numerical[key]))
#     print(key + ":" + str(diff))

#5.7.4 誤差伝播法を使った学習
from dataset.mnist import load_mnist
(X_train, t_train), (X_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

iter_num = 10000
train_size = X_train.shape[0]
batch_size = 100
learning_rate = 0.1

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size/batch_size, 1)

for i in range(iter_num):
    batch_mask = np.random.choice(train_size, batch_size)
    X_batch = X_train[batch_mask]
    t_batch = t_train[batch_mask]

    grad = network.gradient(X_batch, t_batch)

    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= grad[key] * learning_rate

    loss = network.loss(X_batch, t_batch)
    train_loss_list.append(loss)

    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(X_train, t_train)
        test_acc = network.accuracy(X_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
        print(train_acc, test_acc)