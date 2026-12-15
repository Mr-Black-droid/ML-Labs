"""Dense autoencoder. Normalisation and scoring live inside the model, so the
exported ONNX file takes raw log-mel windows and returns one score per window."""
import torch
from torch import nn


def block(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU())


class AutoEncoder(nn.Module):
    def __init__(self, n_mels, frames, widths):
        """widths: sizes of all hidden layers, e.g. [128,128,128,128,8,128,128,128,128]."""
        super().__init__()
        self.n_mels, self.frames, self.widths = n_mels, frames, list(widths)
        sizes = [n_mels * frames] + self.widths
        layers = [block(a, b) for a, b in zip(sizes[:-1], sizes[1:])]
        layers.append(nn.Linear(sizes[-1], n_mels * frames))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mean", torch.zeros(n_mels * frames))
        self.register_buffer("std", torch.ones(n_mels * frames))

    def set_normalisation(self, windows):
        """Per-mel-band statistics computed from normal training data only."""
        bands = windows.reshape(-1, self.n_mels)
        self.mean.copy_(bands.mean(0).repeat(self.frames))
        self.std.copy_(bands.std(0).clamp_min(1e-5).repeat(self.frames))

    def forward(self, x):
        z = (x - self.mean) / self.std
        return ((self.net(z) - z) ** 2).mean(dim=1)


def full_widths(model_cfg):
    hidden = list(model_cfg["hidden"])
    return hidden + [model_cfg["bottleneck"]] + hidden[::-1]


def build_model(cfg, widths=None):
    f = cfg["features"]
    return AutoEncoder(f["n_mels"], f["frames"], widths or full_widths(cfg["model"]))


def save_model(model, path):
    torch.save({"widths": model.widths, "state_dict": model.state_dict()}, path)


def load_model(cfg, path):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(cfg, ckpt["widths"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
