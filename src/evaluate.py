"""Validation metrics between generated and real photos.

Always computed (cheap):
  L1, PSNR, SSIM   pixel / structural agreement with the real photo
  Checker          checkerboard-artefact score (see checkerboard_score); real photos score about 1
With --extra (downloads Inception / AlexNet weights on first use):
  FID              distance between the feature distributions of generated and real images (realism)
  LPIPS            perceptual distance to the real photo

Standalone usage:
    python src/evaluate.py --data_root data/edges2shoes --weights checkpoints/best_generator.pt [--extra]
"""
import argparse

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from dataset import PairedSketchDataset, denorm
from models import load_generator


def checkerboard_score(img01, period=4):
    """How strongly an image repeats with a period of `period` pixels or a divisor of it.

    Transposed convolutions with stride 2 leave a faint grid that repeats every 2 pixels, and
    stacking them repeats it every 4, 8, ... pixels. In the image's power spectrum such a grid is a
    sharp spike at frequencies that are multiples of N / period. Natural images have a smooth
    spectrum there, so each spike is measured against the mean of its 8 neighbouring frequencies.
    Returns one score per image: about 1 = no grid, higher = visible checkerboard.
    """
    g = img01.mean(1)                                   # B, H, W  grey
    g = g - g.mean(dim=(-2, -1), keepdim=True)
    power = torch.fft.fft2(g).abs() ** 2
    neigh = sum(torch.roll(power, (du, dv), dims=(-2, -1))
                for du in (-1, 0, 1) for dv in (-1, 0, 1) if (du, dv) != (0, 0)) / 8
    ratio = power / (neigh + 1e-12)
    h, w = g.shape[-2:]
    us = [u for u in range(0, h, h // period) for v in range(0, w, w // period) if (u, v) != (0, 0)]
    vs = [v for u in range(0, h, h // period) for v in range(0, w, w // period) if (u, v) != (0, 0)]
    return ratio[:, us, vs].mean(1)


class ExtraMetrics:
    """FID and LPIPS (torchmetrics; FID needs the torch-fidelity package)."""

    def __init__(self, device):
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        self.fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)

    def update(self, fake01, real01):
        self.fid.update(real01, real=True)
        self.fid.update(fake01, real=False)
        self.lpips.update(fake01.clamp(0, 1), real01.clamp(0, 1))

    def compute(self):
        return {"FID": self.fid.compute().item(), "LPIPS": self.lpips.compute().item()}


@torch.no_grad()
def evaluate(G, loader, device, extra=False):
    G.eval()
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    more = ExtraMetrics(device) if extra else None
    l1_total, checker_total, n = 0.0, 0.0, 0
    for sketch, real in loader:
        sketch, real = sketch.to(device), real.to(device)
        fake, real01 = denorm(G(sketch)), denorm(real)
        l1_total += torch.abs(fake - real01).mean().item() * sketch.size(0)
        checker_total += checkerboard_score(fake).sum().item()
        n += sketch.size(0)
        psnr.update(fake, real01)
        ssim.update(fake, real01)
        if more:
            more.update(fake, real01)
    out = {"L1": l1_total / n, "PSNR": psnr.compute().item(), "SSIM": ssim.compute().item(),
           "Checker": checker_total / n}
    if more:
        out.update(more.compute())
    return out


@torch.no_grad()
def real_checkerboard(loader):
    """Checkerboard score of the real photos: the baseline a generator should match."""
    total, n = 0.0, 0
    for _, real in loader:
        total += checkerboard_score(denorm(real)).sum().item()
        n += real.size(0)
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/edges2shoes")
    p.add_argument("--weights", default="checkpoints/generator.pt")
    p.add_argument("--max_val", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--extra", action="store_true", help="also compute FID and LPIPS")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G, img_size = load_generator(args.weights, device)
    ds = PairedSketchDataset(args.data_root, "val", img_size, max_samples=args.max_val)
    loader = DataLoader(ds, args.batch_size)
    metrics = evaluate(G, loader, device, extra=args.extra)
    print(f"upsample={G.upsample} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
          + f" | real photos Checker={real_checkerboard(loader):.4f}")


if __name__ == "__main__":
    main()
