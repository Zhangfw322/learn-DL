import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 1. 生成模拟数据（正弦曲线）
def generate_data(seq_len=10, num_samples=1000):
    # 生成正弦曲线数据
    x = np.linspace(0, 30, num_samples + seq_len)
    y = np.sin(x)
    
    # 构建输入序列和目标值（用前seq_len个点预测下一个点）
    X, y_target = [], []
    for i in range(len(y) - seq_len):
        X.append(y[i:i+seq_len])
        y_target.append(y[i+seq_len])
    
    # 转换为PyTorch张量，形状为[样本数, 时间步, 特征数]
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(2)  # 增加特征维度
    y_target = torch.tensor(y_target, dtype=torch.float32).unsqueeze(1)  # 目标值维度匹配
    return X, y_target

# 2. 定义LSTM模型
class SimpleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)  # batch_first=True使输入形状为[batch, seq_len, feature]
        self.fc = nn.Linear(hidden_size, output_size)  # 全连接层输出预测值

    def forward(self, x):
        # LSTM输出: out形状为[batch, seq_len, hidden_size]
        # hidden和cell状态通常不需要用到（除非需要序列到序列预测）
        out, _ = self.lstm(x)
        # 取最后一个时间步的输出用于预测
        out = self.fc(out[:, -1, :])
        return out

# 3. 准备数据
seq_len = 10  # 序列长度
X, y = generate_data(seq_len)

# 划分训练集和测试集
split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# 4. 初始化模型、损失函数和优化器
model = SimpleLSTM()
criterion = nn.MSELoss()  # 均方误差损失
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 5. 训练模型
epochs = 20
batch_size = 32
train_losses = []
test_losses = []

for epoch in range(epochs):
    model.train()  # 训练模式
    epoch_train_loss = 0
    # 分批训练
    for i in range(0, len(X_train), batch_size):
        batch_X = X_train[i:i+batch_size]
        batch_y = y_train[i:i+batch_size]
        
        optimizer.zero_grad()  # 清零梯度
        pred = model(batch_X)  # 前向传播
        loss = criterion(pred, batch_y)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        
        epoch_train_loss += loss.item() * len(batch_X)  # 累计损失
    
    # 计算测试集损失
    model.eval()  # 评估模式
    with torch.no_grad():  # 不计算梯度
        pred_test = model(X_test)
        test_loss = criterion(pred_test, y_test).item()
    
    # 记录平均损失
    train_losses.append(epoch_train_loss / len(X_train))
    test_losses.append(test_loss)
    
    print(f"Epoch {epoch+1}/{epochs}, 训练损失: {train_losses[-1]:.6f}, 测试损失: {test_losses[-1]:.6f}")

# 6. 预测并可视化结果
model.eval()
with torch.no_grad():
    y_pred = model(X_test)

# 转换为numpy用于绘图
y_test_np = y_test.numpy().flatten()
y_pred_np = y_pred.numpy().flatten()

# 绘制损失曲线
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='训练损失')
plt.plot(test_losses, label='测试损失')
plt.title('损失曲线')
plt.xlabel('Epoch')
plt.ylabel('MSE')
plt.legend()

# 绘制预测结果（取前100个点）
plt.subplot(1, 2, 2)
plt.plot(y_test_np[:100], label='真实值')
plt.plot(y_pred_np[:100], label='预测值', linestyle='--')
plt.title('LSTM预测结果')
plt.xlabel('时间步')
plt.ylabel('值')
plt.legend()

plt.tight_layout()
plt.show()