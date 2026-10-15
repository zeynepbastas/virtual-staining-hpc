"""The small U-Net used for every experiment, plus checkpoint load and save.

Design decisions (from the status report):
  * input  = 13 channels, one per brightfield z plane (IN_CHANNELS)
  * output =  2 channels, green neurons and blue nuclei (OUT_CHANNELS)
  * small: `depth` down/up stages (2 or 3) and `base_width` filters in the first stage
  * sigmoid at the end because targets are images in [0, 1]

For timing we use `build_model(seed)`, which gives random weights. A randomly initialized
network does exactly the same arithmetic as a trained one, so its cost per tile is the same.
The trained checkpoint from Somesh is loaded with `load_checkpoint` for the final runs and
the quality evaluation. The checkpoint stores its own architecture config, so loading never
depends on remembering the right constructor arguments.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

IN_CHANNELS = 13
OUT_CHANNELS = 2
DEFAULT_BASE_WIDTH = 16
DEFAULT_DEPTH = 2


class DoubleConv(nn.Module):
    """(conv 3x3, batch norm, ReLU) twice. The basic U-Net block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        out_channels: int = OUT_CHANNELS,
        base_width: int = DEFAULT_BASE_WIDTH,
        depth: int = DEFAULT_DEPTH,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.config = {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "base_width": base_width,
            "depth": depth,
        }
        widths = [base_width * 2**i for i in range(depth + 1)]  # e.g. [16, 32, 64]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for w in widths[:-1]:
            self.encoders.append(DoubleConv(prev, w))
            prev = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-2], widths[-1])

        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for w_out, w_in in zip(reversed(widths[:-1]), reversed(widths[1:])):
            self.upsamplers.append(nn.ConvTranspose2d(w_in, w_out, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(2 * w_out, w_out))  # skip connection doubles the input

        self.head = nn.Sequential(nn.Conv2d(base_width, out_channels, kernel_size=1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        factor = 2 ** self.config["depth"]
        if x.shape[-1] % factor or x.shape[-2] % factor:
            raise ValueError(f"tile size {tuple(x.shape[-2:])} must be divisible by {factor} for depth {self.config['depth']}")
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = upsample(x)
            x = decoder(torch.cat([skip, x], dim=1))
        return self.head(x)


def build_model(seed: int = 0, **config) -> UNet:
    """A U-Net with random weights fixed by `seed`, in eval mode. Used for timing runs."""
    torch.manual_seed(seed)
    model = UNet(**config)
    model.eval()
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model: UNet, path: str | Path) -> None:
    """Save weights together with the architecture config. Training code should use this."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> UNet:
    """Rebuild the U-Net from a checkpoint written by save_checkpoint, in eval mode."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(f"{path} is not a vspipe checkpoint (expected keys 'config' and 'state_dict')")
    model = UNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def get_model(weights: str, seed: int = 0, **config) -> UNet:
    """`weights` is either the word "random" or a path to a checkpoint."""
    if weights == "random":
        return build_model(seed, **config)
    return load_checkpoint(weights)
