import torch
import torch.nn as nn

torch.manual_seed(0)

# 同一个 XOR 数据集
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# 两层神经网络：输入 2 维 -> 隐藏层 8 维 -> 输出 1 维
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
    nn.Sigmoid(),
)

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

for step in range(1000):
    pred = model(X)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    pred = model(X)
    pred_label = (pred > 0.5).int()
    acc = float((pred_label == y.int()).float().mean())
    print("最终 loss:", round(loss.item(), 4))
    print("预测概率:", [round(v, 3) for v in pred.squeeze().tolist()])
    print("预测:", pred_label.squeeze().tolist(), " 真实:", y.squeeze().int().tolist(), " 准确率:", acc)
