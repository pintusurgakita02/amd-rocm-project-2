import torch, torch.nn as nn
class NeRF(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(63, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.sigma = nn.Linear(256, 1)
        self.rgb = nn.Linear(256, 3)
    def pos_enc(self, x, L=10):
        return torch.cat([x]+[torch.sin(2**i*x) for i in range(L)]+[torch.cos(2**i*x) for i in range(L)], -1)
    def forward(self, x, d):
        h = self.net(self.pos_enc(x))
        return torch.sigmoid(self.rgb(h)), torch.relu(self.sigma(h))
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = NeRF().to(device)
    print(f"NeRF on {torch.cuda.get_device_name(0)}, {sum(p.numel() for p in m.parameters())/1e6:.1f}M params")
