"""Validation metrics: L1, PSNR, SSIM between generated and real photos.

Standalone usage:
    python src/evaluate.py --data_root data/edges2shoes --weights checkpoints/generator.pt
"""
import argparse

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

from dataset import PairedSketchDataset, denorm
from models import load_generator


@torch.no_grad()
def evaluate(G, loader, device):
    G.eval()
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    l1_total, n = 0.0, 0
    for sketch, real in loader:
        sketch, real = sketch.to(device), real.to(device)
        fake, real01 = denorm(G(sketch)), denorm(real)
        l1_total += torch.abs(fake - real01).mean().item() * sketch.size(0)
        n += sketch.size(0)
        psnr.update(fake, real01)
        ssim.update(fake, real01)
    return {"L1": l1_total / n, "PSNR": psnr.compute().item(), "SSIM": ssim.compute().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/edges2shoes")
    p.add_argument("--weights", default="checkpoints/generator.pt")
    p.add_argument("--max_val", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G, img_size = load_generator(args.weights, device)
    ds = PairedSketchDataset(args.data_root, "val", img_size, max_samples=args.max_val)
    metrics = evaluate(G, DataLoader(ds, args.batch_size), device)
    print(" ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
