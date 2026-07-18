#3.2.2 ステップ関数の実装
import numpy as np
import matplotlib.pyplot as plt

# def step_function(x):
#     if x > 0:
#         return 1
#     else:
#         return 0

# def step_function(x):
#     y = x > 0
#     return y.astype(np.int16)

# print(step_function(np.array([1,2,3,-1])))

# 3.2.3 ステップ関数のグラフ
# def step_function(x):
#     return np.array(x > 0, dtype=np.int16)

# x = np.arange(-5.0, 5.0, 0.1)
# y = step_function(x)
# plt.plot(x, y)
# plt.ylim(-0.1, 1.1)
# plt.show()

#3.2.4 シグモイド関数の実装
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
# print(sigmoid(np.array([-1.0, 1.0, 2.0])))

# x = np.arange(-5.0, 5.0, 0.1)
# y = sigmoid(x)
# plt.plot(x, y)
# plt.ylim(-0.1, 1.1)
# plt.show()

# 3.2.7 ReLU関数
# def relu(x):
#     return np.maximum(0, x)

#3.3.1 多次元配列
# A = np.array([1, 2, 3, 4])
# print(A.ndim)
# print(A.shape)

# B = np.array([[1, 2], [3, 4], [5, 6]])
# print(B)
# print(B.ndim)
# print(B.shape)

#3.3.2 行列の積
# A = np.array([[1, 2], [3, 4]])
# B = np.array([[5, 6], [7, 8]])
# print(np.dot(A, B))

# A = np.array([[1, 2, 3], [4, 5, 6]])
# B = np.array([[1, 2], [3, 4], [5, 6]])
# print(np.dot(A, B))

#3.3.3　ニューラルネットワークの行列の積
# X = np.array([1, 2])
# W = np.array([[1, 3, 5],[2, 4, 6]])
# Y = np.dot(X, W)
# print(Y)


#3.4.2　各層における信号伝達の実装

def identify_function(x):
    return x

# X = np.array([1.0, 0.5])
# W1 = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
# B1 = np.array([0.1, 0.2, 0.3])

# print(W1.shape)
# print(X.shape)
# print(B1.shape)
# A1 = np.dot(X,W1) + B1
# print(A1)

# Z1 = sigmoid(A1)
# print(Z1)

# W2 = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])
# B2 = np.array([0.1, 0.2])
# A2 = np.dot(Z1, W2) + B2
# Z2 = sigmoid(A2)
# print(Z2)

# W3 = np.array([[0.1, 0.3], [0.2, 0.4]])
# B3 = np.array([0.1, 0.2])
# A3 = np.dot(Z2, W3) + B3
# Y = identify_function(A3)


# 3.5.1 恒等関数とソフトマックス関数
# def softmax(a):
#     exp_a = np.exp(a)
#     sum_exp_a = np.sum(exp_a)
#     y = exp_a / sum_exp_a
#     return y

# print(softmax(np.array([1.0, 0.5, 2.0])))
    # ↑　aの値が大きいとオーバーフローを起こす

#3.5.2 ソフトマックス関数の実装上の注意
def softmax(a):
    c = np.max(a)
    exp_a = np.exp(a - c)
    sum_exp_sum = np.sum(exp_a)
    y = exp_a / sum_exp_sum
    return  y
# y = softmax(np.array([1.0, 0.5, 2.0]))
# print(y)
# print(np.sum(y))


#3.6.1 MNIST データセット
# from tensorflow.keras.datasets import mnist
# from PIL import Image

# def img_show(img):
#     pil_img = Image.fromarray(np.uint8(img))
#     pil_img.show()

# (X_train, t_train), (X_test, t_test) = mnist.load_data()
# img = X_train[0]
# label = t_train[0]
# img_show(img)

#3.6.1 ニューラルネットワークの推論処理
# from tensorflow.keras.datasets import mnist
# import pickle
# from pathlib import Path

# def init_network():
#     path = Path(__file__).parent / "sample_weight.pkl"
#     with open(path, "rb") as f:
#         network = pickle.load(f)
#     return network

# def predict(network, x):
#     W1, W2, W3 = network['W1'], network['W2'], network['W3']
#     b1, b2, b3 = network['b1'], network['b2'], network['b3']

#     a1 = np.dot(x, W1) + b1
#     z1 = sigmoid(a1)
#     a2 = np.dot(z1, W2) + b2
#     z2 = sigmoid(a2)
#     a3 = np.dot(z2, W3) + b3
#     y = softmax(a3)
#     return y

# (x, t), _ = mnist.load_data()
# x = x.reshape(-1, 784)

# network = init_network()
# accuracy_cnt = 0
# for i in range(len(x)):
#     y = predict(network, x[i])
#     p= np.argmax(y) # 最も確率の高い要素のインデックスを取得
#     if p == t[i]:
#         accuracy_cnt += 1

# print("Accuracy:" + str(float(accuracy_cnt) / len(x)))


# 3.6.3 バッチ処理

from tensorflow.keras.datasets import mnist
import pickle
from pathlib import Path

def init_network():
    path = Path(__file__).parent / "sample_weight.pkl"
    with open(path, "rb") as f:
        network = pickle.load(f)
    return network

def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)
    return y

(x, t), _ = mnist.load_data()
x = x.reshape(-1, 784)

network = init_network()

accuracy_cnt = 0
batch_size = 100

for i in range(0, len(x), batch_size):
    x_batch = x[i:i+batch_size]
    y_batch = predict(network, x_batch)
    p= np.argmax(y_batch, axis=1) # 最も確率の高い要素のインデックスを取得
    accuracy_cnt += np.sum(p == t[i:i+batch_size])

print("Accuracy:" + str(float(accuracy_cnt) / len(x)))
