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
# def sigmoid(x):
#     return 1 / (1 + np.exp(-x))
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
X = np.array([1, 2])
W = np.array([[1, 3, 5],[2, 4, 6]])
Y = np.dot(X, W)
print(Y)