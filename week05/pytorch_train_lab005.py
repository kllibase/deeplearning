import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import random
import numpy as np

    # 固定随机种子（选择任意整数，如 42）
seed = 42
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

# 如果使用 GPU，还需固定 CUDA 种子
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class SimpleDNN(nn.Module): 


    def __init__(self, input_size, hidden_sizes, output_size):
        super(SimpleDNN, self).__init__()
               
        layers = []
        prev_size = input_size # 动态创建隐藏层
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_size, output_size)
        self.output_activation = nn.Sigmoid()  # 使用 Sigmoid 输出概率

    def forward(self, x):
        x = self.hidden_layers(x)
        x = self.output_layer(x)
        x = self.output_activation(x)
        return x





# 设置模型参数
input_features = 13  # 数据集有13个输入特征
hidden_neurons = [5]  # 隐藏层神经元数量
output_neurons = 1   # 输出1个概率值，用于二元分类
learning_rate = 0.001 # 学习率


try:
        
    num_epochs = 100
    batch_size = 32
    # 实例化模型
    model = SimpleDNN(input_features, hidden_neurons, output_neurons)
    #损失函数和优化器
    criterion = nn.BCELoss()  # 二重交叉熵损失函数，适用于二元分类
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)  # Adam优化器
    #读取数据
    train_df=pd.read_csv("week05/data/heart_train.csv")
    X_train = torch.tensor(train_df.iloc[:, :-1].values, dtype=torch.float32)
    y_train = torch.tensor(train_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    val_df=pd.read_csv("week05/data/heart_val.csv")
    X_val = torch.tensor(val_df.iloc[:, :-1].values, dtype=torch.float32)
    y_val = torch.tensor(val_df.iloc[:, -1].values, dtype=torch.float32).view(-1, 1)
    
    train_data = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    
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
        
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
    
    print("模型训练完成。")
    torch.save(model.state_dict(), "simple_dnn_model.pth")
    # 在验证集上评估模型
    model.eval()
    
    with torch.no_grad():
        Val_outputs = model(X_val)
        predicted = (Val_outputs.numpy() > 0.5).astype(int)
        accuracy = accuracy_score(y_val.numpy(), predicted)
        recall  = recall_score(y_val.numpy(), predicted)
        f1 = f1_score(y_val.numpy(), predicted)
        
        print(f"验证集准确率: {accuracy * 100:.2f}%")
        print(f"验证集召回率: {recall * 100:.2f}%")
        print(f"验证集F1分数: {f1 * 100:.2f}%")

except Exception as e:
    print(f"发生错误: {e}")