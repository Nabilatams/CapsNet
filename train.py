import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.capsnet import CapsNet

device = "cuda" if torch.cuda.is_available() else "cpu"

def margin_loss(v, labels):
    v_len = torch.norm(v, dim=-1)
    one_hot = F.one_hot(labels, 10).float()
    loss = one_hot * F.relu(0.9 - v_len)**2 + \
           0.5 * (1 - one_hot) * F.relu(v_len - 0.1)**2
    return loss.mean()

transform = transforms.ToTensor()
train_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    torch.utils.data.Subset(train_data, range(2000)),  # dataset diperkecil
    batch_size=32,
    shuffle=True
)

model = CapsNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    print(f"\nMulai Epoch {epoch+1}")
    total_loss = 0.0

    for i, (img, label) in enumerate(train_loader):
        img, label = img.to(device), label.to(device)

        optimizer.zero_grad()
        v, recon = model(img)

        loss = margin_loss(v, label) + 0.005 * F.mse_loss(recon, img)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if i % 50 == 0:
            print(f"  Batch {i}, Loss sementara: {loss.item():.4f}")

    print(f"Epoch {epoch+1} selesai, Total Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "capsnet.pth")
print("\nModel tersimpan sebagai capsnet.pth")
