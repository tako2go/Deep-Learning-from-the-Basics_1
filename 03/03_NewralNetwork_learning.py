import numpy as np
import matplotlib.pyplot as plt

# 4.2 損失関数
# y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]
# t = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]

# # 4.2.1 2乗和誤差
# def mean_squared_error(x, t):
#     return 0.5 + np.sum((y - t)**2)

# print(mean_squared_error(np.array(y), np.array(t)))

# 4.2.1 交差エントロピー誤差
# def cross_entropy_error(y, t):
#     delta = 1e-7 #log関数に0を入れないように調整
#     return -np.sum(t * np.log(y + delta))

# print(cross_entropy_error(np.array(y), np.array(t)))

#4.2.3 ミニバッチ処理
# from tensorflow.keras.datasets import mnist
# from keras.utils import to_categorical
# (X_train, t_train), (X_test, t_test) = mnist.load_data()

# X_train = X_train.reshape(-1, 784) / 255 #正規化
# X_test = X_test.reshape(-1, 784) / 255
# t_train = to_categorical(t_train)
# t_test = to_categorical(t_test)

# print(X_train.shape)
# print(t_train.shape)

# train_sizse = X_train.shape[0]
# batch_size = 10
# batch_mask = np.random.choice(train_sizse, batch_size)
# x_batch = X_train[batch_mask]
# t_batch = t_train[batch_mask]

def cross_entropy_error(y, t):#tがone-hot表現の場合
    omega = 1e-7
    if y.ndim == 1:
        y = y.reshape(1, y.size)
        t = t.reshape(1, t.size)
    batch_size = y.shape[0]
    return -np.sum(t * np.log(y + omega)) / batch_size

# def cross_entropy_error(y, t):# tがラベル表現の場合
#     omega = 1e-7
#     if y.ndim == 1:
#         y = y.reshape(1, y.size)
#         t = t.reshape(1, t.size)
#     batch_size = y.shape[0]
#     return -np.sum(np.log(y[np.arange(batch_size), t] + omega)) / batch_size


# 4.3.1 微分

#悪い例
# def numerical_diff(f, x):
#     h = 10e-50 #小さすぎて丸め誤差発生!!
#     return (f(x+h) - f(x)) / h

def numerical_diff(f, x):
    h = 1e-4 #0.0001
    return (f(x+h) - f(x- h)) / (2*h)#中心差分を用いることで誤差が減る

def function_1(x):
    return 0.01*x**2 + 0.1*x

# x = np.arange(0.0, 20.0, 0.1)
# y = function_1(x)
# plt.xlabel("x")
# plt.ylabel("y")
# plt.plot(x, y)
# # print(numerical_diff(function_1, 5))
# a = numerical_diff(function_1, 5)
# b = function_1(5) - a * 5
# plt.plot(x, a*x + b)
# plt.show()

# 4.3.3 偏微分
def function_2(x):
    return x[0]**2 + x[1]**2

# fig = plt.figure()
# ax = fig.add_subplot(projection="3d")

# x = np.array([np.arange(-3, 3, 0.1), np.arange(-3, 3, 0.1)])


# X1, X2 = np.meshgrid(x[0], x[1])#すべての座標を作成する
# y = function_2([X1, X2])
# ax.plot_wireframe(X1, X2, y)

# plt.show()

# #   x0 = 3, x1 = 4のときのx0に対する偏微分
# def function_temp1(x0):
#     return x0*x0 + 4.0 ** 2.0

# print(numerical_diff(function_temp1, 3))

# #   x0 = 3, x1 = 4のときのx1に対する偏微分
# def function_temp2(x1):
#     return x1*x1 + 4.0 ** 2.0

# print(numerical_diff(function_temp2, 4))


# 4.4 勾配
def numerical_gradient(f, x):
    h = 1e-4#0.0001
    grad = np.zeros_like(x)#xと同じ形状で要素がすべて0の配列

    for idx in range(x.size):
        tmp_val = x[idx]
        x[idx] = tmp_val + h
        fxh1 = f(x)

        x[idx] = tmp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = tmp_val
    return grad

# t = numerical_gradient(function_2, np.array([0., 2.0]))
# print(t)


#4.4.1 勾配法
def gradient_descent(f, init_x, lr= 0.01, step_num = 100):
    x = init_x
    for i in range(step_num):
        grad = numerical_gradient(f, x)
        x -= grad * lr
    return x

#問:f(x0, x1) = x0^2 + x1^2の最小値を勾配法で求めよ
# print(function_2([-3.0, 4.0]))
#初期値をx0 = -3.0, x1 = 4.0とする

# init_x = np.array([-3.0, 4.0])
# x = gradient_descent(function_2, init_x=init_x, lr=0.1, step_num=100)
# print(x)

#4.4.2 ニューラルネットワークに対する勾配
# import sys
# from pathlib import Path
# # 現在のファイルの親の親を追加
# sys.path.append(str(Path(__file__).resolve().parent.parent))
# from common.functions import softmax, cross_entropy_error
# from common.gradient import numerical_gradient


# class simpleNet:
#     def __init__(self):
#         self.W = np.random.randn(2, 3) #重みを初期化（ガウス分布）  

#     def predict(self, x):
#         return np.dot(x, self.W)

#     def loss(self, x, t):
#         z = self.predict(x)
#         y = softmax(z)
#         loss = cross_entropy_error(y, t)
#         return loss

# net = simpleNet()
# x = np.array([0.6, 0.9])
# t = np.array([0, 0, 1])
# # print(net.predict(x))


# f=lambda w:net.loss(x, t)#損失をもとめるダミー関数

# dW = numerical_gradient(f, net.W)#fは引数によらず net.loss(x, t)を求めてくれるから、(net.W)を変えたときの損失を求めてくれる
# print(net.W)
# print(dW)

# # 4.5.1 2層ニューラルネットワークのクラス
import sys
from pathlib import Path
# 現在のファイルの親の親を追加
sys.path.append(str(Path(__file__).resolve().parent.parent))
from common.functions import *
from common.gradient import numerical_gradient

class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params={}
        self.params['W1']=weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1']=np.zeros(hidden_size)
        self.params['W2']=weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2']=np.zeros(output_size)

    def predict(self, x):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)
        return y

    def loss(self, x, t):
        y = self.predict(x)
        return cross_entropy_error(y, t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)
        accuracy = np.sum(y==t)/float(x.shape[0])
        return accuracy
    
    def numerical_gradient(self, x, t):
        loss_W = lambda W:self.loss(x, t)

        grads={}
        grads['W1']=numerical_gradient(loss_W, self.params['W1'])
        grads['b1']=numerical_gradient(loss_W, self.params['b1'])
        grads['W2']=numerical_gradient(loss_W, self.params['W2'])
        grads['b2']=numerical_gradient(loss_W, self.params['b2'])
        return grads



from keras.datasets import mnist
from keras.utils import to_categorical

(X_train, t_train) , (X_test, t_test) = mnist.load_data()


X_train, X_test = X_train.reshape(X_train.shape[0], -1)[:6000] / 255, X_test.reshape(X_test.shape[0], -1)[:1000] / 255
t_train, t_test = to_categorical(t_train)[:6000], to_categorical(t_test)[:1000]

train_loss_list = []

#ハイパーパラメータ
iters_num = 1000
train_size = X_train.shape[0]
batch_size = 5
learning_rate = 0.1
net = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)
# print(net.params['W1'].shape)

# print(X_train.shape)
# print(X_test.shape)
# print(t_train.shape)
# print(t_test.shape)

for i in range(iters_num):
    print(i)
    
    batch_mask = np.random.choice(train_size, batch_size)
    X_batch = X_train[batch_mask]
    t_batch = t_train[batch_mask]
    print("勾配計算開始")
    grad = net.numerical_gradient(X_batch, t_batch)
    print("勾配計算終了")
    for key in ('W1', 'b1', 'W2', 'b2'):
        net.params[key] -= learning_rate * grad[key]

    loss = net.loss(X_batch, t_batch)
    train_loss_list.append(loss)

plt.plot(range(0, iters_num), train_loss_list)
plt.show()