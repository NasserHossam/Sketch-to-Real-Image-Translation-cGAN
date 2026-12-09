"""Pix2Pix networks (Isola et al., 2017).

Generator:     U-Net with skip connections (preserves sketch structure).
Discriminator: 70x70 PatchGAN conditioned on the sketch (judges local realism).
"""
import math

import torch
import torch.nn as nn


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat([self.block(x), skip], dim=1)


class UNetGenerator(nn.Module):
    """U-Net that halves the image down to a 1x1 bottleneck and back up.

    Depth = log2(img_size): 8 levels for 256 px (the paper's U-Net-256),
    7 levels for 128 px. Each decoder level is concatenated with the matching
    encoder level (skip connection) so the sketch's lines reach the output.
    """

    def __init__(self, in_ch=3, out_ch=3, ngf=64, img_size=256):
        super().__init__()
        depth = int(math.log2(img_size))
        if 2 ** depth != img_size or depth < 5:
            raise ValueError(f"img_size must be a power of two >= 32, got {img_size}")
        n_extra = depth - 5  # extra 8*ngf levels between the 4 standard ones and the bottleneck

        self.downs = nn.ModuleList([
            Down(in_ch, ngf, norm=False),
            Down(ngf, ngf * 2),
            Down(ngf * 2, ngf * 4),
            Down(ngf * 4, ngf * 8),
            *[Down(ngf * 8, ngf * 8) for _ in range(n_extra)],
        ])
        self.bottleneck = nn.Sequential(nn.Conv2d(ngf * 8, ngf * 8, 4, 2, 1), nn.ReLU(inplace=True))

        ups = [Up(ngf * 8, ngf * 8, dropout=True)]
        ups += [Up(ngf * 16, ngf * 8, dropout=len(ups) + i < 3) for i in range(n_extra)]
        ups += [Up(ngf * 16, ngf * 4), Up(ngf * 8, ngf * 2), Up(ngf * 4, ngf)]
        self.ups = nn.ModuleList(ups)
        self.final = nn.Sequential(nn.ConvTranspose2d(ngf * 2, out_ch, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
        x = self.bottleneck(x)
        for up, skip in zip(self.ups, reversed(skips)):
            x = up(x, skip)
        return self.final(x)


def save_generator(G, path, img_size):
    torch.save({"G": G.state_dict(), "img_size": img_size}, path)


def load_generator(path, device):
    """Load weights saved by save_generator; the image size comes from the file."""
    ck = torch.load(path, map_location=device)
    G = UNetGenerator(img_size=ck["img_size"]).to(device)
    G.load_state_dict(ck["G"])
    G.eval()
    return G, ck["img_size"]


class PatchGANDiscriminator(nn.Module):
    """Takes (sketch, image) concatenated on channels; outputs a 30x30 map of
    real/fake logits, each covering a 70x70 receptive field."""

    def __init__(self, in_ch=6, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            Down(in_ch, ndf, norm=False),                      # 128
            Down(ndf, ndf * 2),                                # 64
            Down(ndf * 2, ndf * 4),                            # 32
            nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1, bias=False),  # 31
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),                    # 30
        )

    def forward(self, sketch, image):
        return self.net(torch.cat([sketch, image], dim=1))


def init_weights(m):
    """N(0, 0.02) init from the pix2pix paper."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
