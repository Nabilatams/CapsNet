import torch
import torch.nn.functional as F

def squash(x, dim=-1):
    norm = torch.norm(x, dim=dim, keepdim=True)
    return (norm**2 / (1 + norm**2)) * (x / (norm + 1e-8))

def routing(u_hat, num_iterations=3):
    batch, num_caps_i, num_caps_j, dim = u_hat.size()
    b = torch.zeros(batch, num_caps_i, num_caps_j, device=u_hat.device)

    for _ in range(num_iterations):
        c = F.softmax(b, dim=2)
        s = (c.unsqueeze(-1) * u_hat).sum(dim=1)
        v = squash(s)
        b = b + (u_hat * v.unsqueeze(1)).sum(dim=-1)

    return v
