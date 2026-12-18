"""The named image networks (LeNet, VGG, ResNet, vision transformer, gMLP, U-Net) against torch modules built layer
by layer with the same parameter names, run with the same weights (float64), in evaluation mode and, for the networks
with batch statistics, in training mode as well."""

from collections import OrderedDict

import numpy as np
import torch
from omai_oracle.fixture import Case, case
from omai_oracle.helpers import FloatArray, rng
from omai_oracle.torch_helpers import to_numpy, to_torch
from torch import nn

REFERENCE: dict[str, str] = {"torch": torch.__version__}


def state_of(m: nn.Module) -> dict[str, FloatArray]:
    return {k: to_numpy(v) for k, v in m.state_dict().items()}


def named(**parts: nn.Module) -> nn.Sequential:
    return nn.Sequential(OrderedDict(parts))


def lenet() -> nn.Sequential:
    return named(
        conv1=nn.Conv2d(2, 3, 5, padding=2),
        act1=nn.Tanh(),
        pool1=nn.AvgPool2d(2),
        conv2=nn.Conv2d(3, 4, 5, padding=2),
        act2=nn.Tanh(),
        pool2=nn.AvgPool2d(2),
        flatten=nn.Flatten(),
        fc1=nn.Linear(16, 8),
        act3=nn.Tanh(),
        fc2=nn.Linear(8, 6),
        act4=nn.Tanh(),
        fc3=nn.Linear(6, 3),
    )


def vgg() -> nn.Sequential:
    return named(
        conv1_1=nn.Conv2d(1, 3, 3, padding=1, bias=False),
        bn1_1=nn.BatchNorm2d(3),
        relu1_1=nn.ReLU(),
        conv1_2=nn.Conv2d(3, 3, 3, padding=1, bias=False),
        bn1_2=nn.BatchNorm2d(3),
        relu1_2=nn.ReLU(),
        pool1=nn.MaxPool2d(2),
        conv2_1=nn.Conv2d(3, 4, 3, padding=1, bias=False),
        bn2_1=nn.BatchNorm2d(4),
        relu2_1=nn.ReLU(),
        conv2_2=nn.Conv2d(4, 4, 3, padding=1, bias=False),
        bn2_2=nn.BatchNorm2d(4),
        relu2_2=nn.ReLU(),
        pool2=nn.MaxPool2d(2),
        flatten=nn.Flatten(),
        fc1=nn.Linear(16, 6),
        act1=nn.ReLU(),
        fc2=nn.Linear(6, 3),
    )


class BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample: nn.Sequential | None = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(h + (x if self.downsample is None else self.downsample(x)))


def resnet() -> nn.Sequential:
    return named(
        conv1=nn.Conv2d(1, 3, 3, padding=1, bias=False),
        bn1=nn.BatchNorm2d(3),
        relu=nn.ReLU(),
        layer1=nn.Sequential(BasicBlock(3, 3, 1), BasicBlock(3, 3, 1)),
        layer2=nn.Sequential(BasicBlock(3, 5, 2), BasicBlock(5, 5, 1)),
        pool=nn.AdaptiveAvgPool2d(1),
        flatten=nn.Flatten(),
        fc=nn.Linear(5, 3),
    )


class PatchEmbed(nn.Module):
    def __init__(self, patch: int, channels: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(channels, dim, patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Tokens(nn.Module):
    def __init__(self, tokens: int, dim: int, class_token: bool) -> None:
        super().__init__()
        length = tokens + (1 if class_token else 0)
        self.pos_embed = nn.Parameter(torch.randn(1, length, dim) * 0.3)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.3) if class_token else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cls_token is not None:
            x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        return x + self.pos_embed


class Pool(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1) if self.mode == "mean" else x[:, 0]


def vit(pooling: str) -> nn.Sequential:
    def block() -> nn.Module:
        return nn.TransformerEncoderLayer(
            8, 2, dim_feedforward=12, dropout=0.0, activation="gelu", norm_first=True, batch_first=True
        )

    return named(
        patch_embed=PatchEmbed(4, 2, 8),
        tokens=Tokens(4, 8, pooling == "cls"),
        block1=block(),
        block2=block(),
        norm=nn.LayerNorm(8),
        pool=Pool(pooling),
        head=nn.Linear(8, 3),
    )


class SpatialGatingUnit(nn.Module):
    def __init__(self, dim: int, tokens: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim // 2)
        self.proj = nn.Linear(tokens, tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = x.chunk(2, dim=-1)
        return u * self.proj(self.norm(v).transpose(1, 2)).transpose(1, 2)


class GatedMlpBlock(nn.Module):
    def __init__(self, dim: int, ff: int, tokens: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, ff)
        self.act = nn.GELU()
        self.sgu = SpatialGatingUnit(ff, tokens)
        self.proj_out = nn.Linear(ff // 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj_out(self.sgu(self.act(self.proj_in(self.norm(x)))))


def gmlp() -> nn.Sequential:
    return named(
        patch_embed=PatchEmbed(4, 2, 8),
        block1=GatedMlpBlock(8, 12, 4),
        block2=GatedMlpBlock(8, 12, 4),
        norm=nn.LayerNorm(8),
        pool=Pool("mean"),
        head=nn.Linear(8, 3),
    )


class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))


class Down(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv = DoubleConv(cin, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.max_pool2d(x, 2))


class Up(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cin // 2, 2, stride=2)
        self.conv = DoubleConv(cin // 2 + cout, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inc = DoubleConv(1, 2)
        self.down1 = Down(2, 4)
        self.down2 = Down(4, 6)
        self.up1 = Up(6, 4)
        self.up2 = Up(4, 2)
        self.outc = nn.Conv2d(2, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.inc(x)
        b = self.down1(a)
        c = self.down2(b)
        return self.outc(self.up2(self.up1(c, b), a))


def cases() -> list[Case]:
    g = rng(911)
    torch.manual_seed(911)

    def images(n: int, channels: int) -> FloatArray:
        return np.asarray(g.normal(size=(n, channels, 8, 8)), dtype=np.float64)

    out: list[Case] = []
    builds: list[tuple[str, nn.Module, int, bool]] = [
        ("lenet", lenet(), 2, False),
        ("vgg", vgg(), 1, True),
        ("resnet", resnet(), 1, True),
        ("vit/cls", vit("cls"), 2, False),
        ("vit/mean", vit("mean"), 2, False),
        ("gmlp", gmlp(), 2, False),
        ("unet", UNet(), 1, True),
    ]
    for name, net, channels, statistics in builds:
        net = net.double()
        if statistics:
            # One training pass, so the running statistics that evaluation uses are not their initial values.
            net(to_torch(images(5, channels)))
        x = images(3, channels)
        state = state_of(net)
        y = to_numpy(net.eval()(to_torch(x)))
        out.append(case(f"{name}/eval", name, [x], y, state=state, training=False, rtol=1e-11, atol=1e-11))
        if statistics:
            y = to_numpy(net.train()(to_torch(x)))
            out.append(case(f"{name}/train", name, [x], y, state=state, training=True, rtol=1e-11, atol=1e-11))
    return out
