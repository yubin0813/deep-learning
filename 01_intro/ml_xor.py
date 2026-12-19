import numpy as np

# XOR 数据集：4 个样本，2 个输入特征，1 个标签
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)


def train_logistic(features):
    """用梯度下降训练逻辑回归（线性模型）"""
    w = np.zeros((features.shape[1], 1))
    b = 0.0
    lr = 0.5
    for _ in range(2000):
        z = features @ w + b
        p = 1 / (1 + np.exp(-z))
        loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
        dw = features.T @ (p - y) / len(y)
        db = np.mean(p - y)
        w -= lr * dw
        b -= lr * db
    return w, b, float(loss)


# 情况一：只用原始特征 (x1, x2)
# 情况二：人工加一个交互特征 x1 * x2（特征工程）
cases = [
    ("原始特征 (x1, x2)", X),
    ("人工加特征 (x1, x2, x1*x2)", np.hstack([X, X[:, 0:1] * X[:, 1:2]])),
]

for name, features in cases:
    w, b, loss = train_logistic(features)
    prob = 1 / (1 + np.exp(-(features @ w + b)))
    pred = (prob > 0.5).astype(int)
    acc = float(np.mean(pred == y))
    print(name)
    print("  最终 loss:", round(loss, 4))
    print("  预测:", pred.ravel().tolist(), " 真实:", y.ravel().tolist(), " 准确率:", acc)
