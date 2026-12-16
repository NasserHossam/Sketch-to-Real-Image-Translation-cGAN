"""Compare two generators trained identically except for the upsampling layer.

    python tools/compare_upsampling.py --data_root data/edges2handbags \
        --deconv runs/deconv/best_generator.pt --resize runs/resize/best_generator.pt [--extra]

Evaluates both on the same validation images (L1, PSNR, SSIM, checkerboard score, and with
--extra FID and LPIPS), and writes to --out (default outputs/experiments/upsampling_<dataset>/):
  results.md     metric table, including the real photos' checkerboard score as the baseline
  results.json
  examples.png   rows: sketch / transposed conv / resize-conv / real photo
  zoom.png       the same, 4x enlarged centre crops (a quarter of the image size), where the checkerboard is visible
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from dataset import PairedSketchDataset, denorm  # noqa: E402
from evaluate import evaluate, real_checkerboard  # noqa: E402
from models import load_generator  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--deconv", required=True, help="weights trained with --upsample deconv")
    p.add_argument("--resize", required=True, help="weights trained with --upsample resize")
    p.add_argument("--max_val", type=int, default=200)
    p.add_argument("--extra", action="store_true", help="also compute FID and LPIPS")
    p.add_argument("--n_examples", type=int, default=6)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    name = os.path.basename(os.path.normpath(args.data_root))
    out = args.out or os.path.join(ROOT, "outputs", "experiments", f"upsampling_{name}")
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = {}
    for label, path in (("deconv", args.deconv), ("resize", args.resize)):
        G, size = load_generator(path, device)
        if G.upsample != label:
            raise SystemExit(f"{path} was trained with --upsample {G.upsample}, expected {label}")
        models[label] = (G, size)
    sizes = {s for _, s in models.values()}
    if len(sizes) != 1:
        raise SystemExit(f"both models must use the same image size, got {sorted(sizes)}")
    size = sizes.pop()

    val = PairedSketchDataset(args.data_root, "val", size, max_samples=args.max_val)
    loader = DataLoader(val, batch_size=8)
    results = {label: evaluate(G, loader, device, extra=args.extra) for label, (G, _) in models.items()}
    baseline = real_checkerboard(loader)
    for label, r in results.items():
        print(label, " ".join(f"{k}={v:.4f}" for k, v in r.items()))
    print(f"real photos Checker={baseline:.4f}")

    # table
    keys = list(results["deconv"])
    better = {"L1": "↓", "PSNR": "↑", "SSIM": "↑", "Checker": "↓ (photos ≈ %.2f)" % baseline, "FID": "↓", "LPIPS": "↓"}
    names = {"deconv": "Transposed conv (paper)", "resize": "Resize + conv"}
    lines = [f"**{name}**, {size} px, {len(val)} validation images", "",
             "| Upsampling | " + " | ".join(f"{k} {better[k]}" for k in keys) + " |",
             "|---|" + "---|" * len(keys)]
    for label, r in results.items():
        lines.append(f"| {names[label]} | " + " | ".join(f"{r[k]:.3f}" if k != "PSNR" else f"{r[k]:.2f}" for k in keys) + " |")
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"dataset": name, "img_size": size, "val_images": len(val),
                   "real_checker": baseline, "results": results}, f, indent=1)

    # example grids
    idx = [int(i * (len(val) - 1) / max(1, args.n_examples - 1)) for i in range(args.n_examples)]
    sketch = torch.stack([val[i][0] for i in idx]).to(device)
    real = torch.stack([val[i][1] for i in idx]).to(device)
    with torch.no_grad():
        rows = [denorm(sketch)] + [denorm(G(sketch)) for G, _ in models.values()] + [denorm(real)]
    save_image(torch.cat(rows), os.path.join(out, "examples.png"), nrow=len(idx), padding=4, pad_value=1)
    c = size // 4  # crop from the centre (64 x 64 at 256 px), where the object usually is
    crops = [F.interpolate(r[:, :, size // 2 - c // 2:size // 2 + c // 2, size // 2 - c // 2:size // 2 + c // 2],
                           scale_factor=4, mode="nearest") for r in rows]
    save_image(torch.cat(crops), os.path.join(out, "zoom.png"), nrow=len(idx), padding=4, pad_value=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
