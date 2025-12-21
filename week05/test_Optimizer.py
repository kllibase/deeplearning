import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
import random
import numpy as np

# 固定随机种子
seed = 42
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

class SimpleDNN(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super(SimpleDNN, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_size, output_size)
        self.output_activation = nn.Sigmoid()

    def forward(self, x):
        x = self.hidden_layers(x)
        x = self.output_layer(x)
        x = self.output_activation(x)
        return x

def train_and_evaluate(optimizer_name, learning_rate, num_epochs=100, batch_size=32):
    """训练模型并返回结果"""
    # 设置模型
    model = SimpleDNN(13, [5], 1)
    criterion = nn.BCELoss()
    
    # 选择优化器
    if optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_name == 'RMSprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    
    # 读取数据
    train_df = pd.read_csv("week05/data/heart_train.csv")
    X_train = torch.tensor(train_df.iloc[:, :-1].values, dtype=torch.float32)
    y_train = torch.tensor(train_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    
    val_df = pd.read_csv("week05/data/heart_val.csv")
    X_val = torch.tensor(val_df.iloc[:, :-1].values, dtype=torch.float32)
    y_val = torch.tensor(val_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    
    train_data = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    # 训练模型
    final_loss = 0.0
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        final_loss = running_loss / len(train_loader)
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch [{epoch+1}/{num_epochs}], Loss: {final_loss:.4f}")
    
    # 在验证集上评估
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val)
        predicted = (val_outputs.numpy() > 0.5).astype(int)
        accuracy = accuracy_score(y_val.numpy(), predicted)
        recall = recall_score(y_val.numpy(), predicted)
        f1 = f1_score(y_val.numpy(), predicted)
    
    return {
        'optimizer': optimizer_name,
        'learning_rate': learning_rate,
        'final_loss': final_loss,
        'accuracy': accuracy,
        'recall': recall,
        'f1': f1
    }

# 实验配置
optimizers = ['SGD', 'Adam', 'RMSprop']
learning_rates = [0.001, 0.01, 0.1]  # 三种不同的学习率

# 运行所有实验
results = []
for opt in optimizers:
    for lr in learning_rates:
        print(f"\n{'='*50}")
        print(f"训练模型: 优化器={opt}, 学习率={lr}")
        print(f"{'='*50}")
        result = train_and_evaluate(opt, lr)
        results.append(result)
        print(f"结果: 准确率={result['accuracy']:.4f}, 召回率={result['recall']:.4f}, F1={result['f1']:.4f}")

# 保存结果
results_df = pd.DataFrame(results)
results_df.to_csv('week05/optimizer_comparison_results.csv', index=False)
print("\n实验结果已保存到 optimizer_comparison_results.csv")
print(results_df.to_string())