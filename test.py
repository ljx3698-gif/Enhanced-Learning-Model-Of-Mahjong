import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
# 检查GPU是否可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"🌐 CUDA优化已启用: {torch.cuda.get_device_name(0)}")
    print(f"🌐 CUDA版本: {torch.version.cuda}")
    print(f"🌐 可用GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("🌐 GPU不可用，使用CPU模式"   )
# 准备数据集
train_data = torchvision.datasets.CIFAR10(root='./data', train=True, transform=torchvision.transforms.ToTensor(), download=True)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
# 创建模型并迁移到GPU
model = nn.Sequential(nn.Conv2d(3, 32, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 16 * 16, 10))
model.to(device)
# 设置损失函数和优化器
loss_fn = nn.CrossEntropyLoss().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
# 训练模型
for epoch in range(10):
   for imgs, labels in train_loader:
       imgs, labels = imgs.to(device), labels.to(device)
       outputs = model(imgs)
       loss = loss_fn(outputs, labels)
       optimizer.zero_grad()
       loss.backward()
       optimizer.step()
   print(f"Epoch {epoch}, Loss: {loss.item()}")
# 保存模型
torch.save(model.state_dict(), 'model.pth')