"""The network: y = conv3(relu(conv2(relu(conv1(x))))), 125 Hz in, 125 Hz out, 3,169 numbers."""
import numpy as np
import torch
import torch.nn as nn

SHAPES = {"w1": (8, 1, 33), "b1": (8,), "w2": (8, 8, 33), "b2": (8,), "w3": (1, 8, 97), "b3": (1,)}


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 8, 33, padding=16)
        self.c2 = nn.Conv1d(8, 8, 33, padding=16)
        self.c3 = nn.Conv1d(8, 1, 97, padding=48)

    def forward(self, x, inner=False):
        h1 = torch.relu(self.c1(x))
        h2 = torch.relu(self.c2(h1))
        y = self.c3(h2)
        return (y, h1, h2) if inner else y

    def numbers(self) -> dict:
        return {f"{k}{i}": p for i, c in ((1, self.c1), (2, self.c2), (3, self.c3)) for k, p in (("w", c.weight), ("b", c.bias))}


def load(path) -> TinyNet:
    z, net = np.load(path), TinyNet()
    with torch.no_grad():
        for k, p in net.numbers().items():
            a = np.asarray(z[k], np.float32)
            assert a.shape == SHAPES[k], f"{k} has shape {a.shape}, should be {SHAPES[k]}"
            assert np.isfinite(a).all(), f"{k} has values that are not finite"
            p.copy_(torch.from_numpy(a))
    return net.eval()


def save(net: TinyNet, path):
    np.savez(path, **{k: p.detach().cpu().numpy() for k, p in net.numbers().items()})
