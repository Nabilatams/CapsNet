import torch
import torch.nn as nn
import torch.nn.functional as F
from models.routing import routing, squash

class PrimaryCapsules(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(256, 8 * 32, kernel_size=9, stride=2)

    def forward(self, x):
        x = self.conv(x)
        batch = x.size(0)
        x = x.view(batch, 8, 32, -1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch, -1, 32)
        return squash(x)

class DigitCapsules(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(0.01 * torch.randn(1, 288, 10, 16, 32))

    def forward(self, x):
        batch = x.size(0)
        x = x.unsqueeze(2).unsqueeze(-1)
        W = self.W.repeat(batch, 1, 1, 1, 1)
        u_hat = torch.matmul(W, x).squeeze(-1)
        return routing(u_hat)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16 * 10, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(-1, 1, 28, 28)

class CapsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 256, kernel_size=9)
        self.primary = PrimaryCapsules()
        self.digit = DigitCapsules()
        self.decoder = Decoder()

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.primary(x)
        digit_caps = self.digit(x)
        lengths = torch.norm(digit_caps, dim=-1)
        preds = lengths.max(dim=1)[1]

        masked = torch.zeros_like(digit_caps)
        masked[torch.arange(x.size(0)), preds] = digit_caps[torch.arange(x.size(0)), preds]

        recon = self.decoder(masked.view(x.size(0), -1))
        return digit_caps, recon
