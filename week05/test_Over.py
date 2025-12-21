import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
import random
import numpy as np
import matplotlib.pyplot as plt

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

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_model(hidden_sizes, num_epochs=100, batch_size=32):
    """训练模型并记录训练集和验证集性能"""
    model = SimpleDNN(13, hidden_sizes, 1)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\n模型结构: 输入层(13) -> 隐藏层{hidden_sizes} -> 输出层(1)")
    print(f"模型参数量: {count_parameters(model)}")
    
    # 读取数据
    train_df = pd.read_csv("week05/data/heart_train.csv")
    X_train = torch.tensor(train_df.iloc[:, :-1].values, dtype=torch.float32)
    y_train = torch.tensor(train_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    
    val_df = pd.read_csv("week05/data/heart_val.csv")
    X_val = torch.tensor(val_df.iloc[:, :-1].values, dtype=torch.float32)
    y_val = torch.tensor(val_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    
    train_data = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
    # 记录训练过程
    train_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(num_epochs):
        # 训练
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # 在训练集上评估
        model.eval()
        with torch.no_grad():
            train_outputs = model(X_train)
            train_predicted = (train_outputs.numpy() > 0.5).astype(int)
            train_acc = accuracy_score(y_train.numpy(), train_predicted)
            train_accuracies.append(train_acc)
            
            # 在验证集上评估
            val_outputs = model(X_val)
            val_predicted = (val_outputs.numpy() > 0.5).astype(int)
            val_acc = accuracy_score(y_val.numpy(), val_predicted)
            val_accuracies.append(val_acc)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, "
                  f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
    
    # 最终评估
    model.eval()
    with torch.no_grad():
        train_outputs = model(X_train)
        train_predicted = (train_outputs.numpy() > 0.5).astype(int)
        train_acc = accuracy_score(y_train.numpy(), train_predicted)
        train_recall = recall_score(y_train.numpy(), train_predicted)
        train_f1 = f1_score(y_train.numpy(), train_predicted)
        
        val_outputs = model(X_val)
        val_predicted = (val_outputs.numpy() > 0.5).astype(int)
        val_acc = accuracy_score(y_val.numpy(), val_predicted)
        val_recall = recall_score(y_val.numpy(), val_predicted)
        val_f1 = f1_score(y_val.numpy(), val_predicted)
    
    return {
        'model_structure': str(hidden_sizes),
        'parameters': count_parameters(model),
        'train_loss': train_losses[-1],
        'train_acc': train_acc,
        'train_recall': train_recall,
        'train_f1': train_f1,
        'val_acc': val_acc,
        'val_recall': val_recall,
        'val_f1': val_f1,
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies
    }

# 实验配置
print("="*60)
print("过拟合实验: 对比不同模型规模")
print("="*60)

# 原始模型
print("\n【实验1】原始模型 (较小规模)")
result_small = train_model([50])

# 扩大模型1: 增加隐藏层维度
print("\n【实验2】增加隐藏层维度")
result_medium = train_model([256,128,122])

# 扩大模型2: 增加隐藏层数量和维度
print("\n【实验3】增加隐藏层数量和维度 (最大规模)")
result_large = train_model([1000, 500, 250])

# 汇总结果
results = [result_small, result_medium, result_large]
results_df = pd.DataFrame([{
    '模型结构': r['model_structure'],
    '参数量': r['parameters'],
    '训练集准确率': f"{r['train_acc']:.4f}",
    '训练集召回率': f"{r['train_recall']:.4f}",
    '训练集F1': f"{r['train_f1']:.4f}",
    '验证集准确率': f"{r['val_acc']:.4f}",
    '验证集召回率': f"{r['val_recall']:.4f}",
    '验证集F1': f"{r['val_f1']:.4f}",
    '过拟合程度': f"{(r['train_acc'] - r['val_acc']):.4f}"
} for r in results])

print("\n" + "="*60)
print("实验结果汇总")
print("="*60)
print(results_df.to_string(index=False))
