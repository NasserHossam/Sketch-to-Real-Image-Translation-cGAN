"""Collect final results for every trained dataset into outputs/final/.

A model trained on Kaggle (notebooks/train_kaggle.ipynb) is picked up the same way: put its
best_generator.pt in checkpoints/<dataset>/ and its train_log.txt in outputs/<dataset>/.

For each dataset with a best_generator.pt:
  - evaluates it on the validation set (L1 / PSNR / SSIM)
  - saves an 8-example grid: sketch / generated / real   (<name>_comparison.png)
  - parses every epoch's validation scores out of the training logs
Then writes results.json, results.md (tables) and training-curve charts.

    python tools/make_results.py
"""
import glob
import json
import os
import re
import sys

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
from dataset import PairedSketchDataset, denorm  # noqa: E402
from evaluate import evaluate  # noqa: E402
from models import load_generator  # noqa: E402

# name, data folder, checkpoint folder, folder holding its training logs, label
DATASETS = [
    ("edges2shoes", "data/edges2shoes", "checkpoints", "outputs", "Edges2Shoes"),
    ("edges2handbags", "data/edges2handbags", "checkpoints/edges2handbags", "outputs/edges2handbags", "Edges2Handbags"),
    ("sketchy", "data/sketchy", "checkpoints/sketchy", "outputs/sketchy", "Sketchy"),
]
MAX_VAL = 200  # same validation size for every dataset (Sketchy has 3,671; a fixed random 200 is used)
OUT = "outputs/final"
EPOCH_RE = re.compile(r"Epoch (\d+) done in (\d+)s \|(?: lr=([\d.e+-]+))? L1=([\d.]+) PSNR=([\d.]+) SSIM=([\d.]+)")
COLORS = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
MARKERS = ["o", "s", "^"]


def parse_epochs(log_dir):
    """Per-epoch val scores from every train*.txt in log_dir; later files win (resumed runs)."""
    epochs = {}
    logs = sorted(glob.glob(os.path.join(log_dir, "train*.txt")), key=os.path.getmtime)
    for path in logs:
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read().replace("\r", "\n")
        for m in EPOCH_RE.finditer(text):
            e = int(m.group(1))
            epochs[e] = {"epoch": e, "seconds": int(m.group(2)),
                         "lr": float(m.group(3)) if m.group(3) else 2e-4,
                         "L1": float(m.group(4)), "PSNR": float(m.group(5)), "SSIM": float(m.group(6))}
    return [epochs[k] for k in sorted(epochs)]


def plot_curves(results):
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, better in (("L1", "lower is better"), ("SSIM", "higher is better")):
        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
        for i, r in enumerate(results):
            xs = [e["epoch"] for e in r["epochs"]]
            ys = [e[metric] for e in r["epochs"]]
            if not xs:
                continue
            ax.plot(xs, ys, color=COLORS[i], lw=2, marker=MARKERS[i], ms=5,
                    mec="white", mew=1.5, label=r["label"])
            ax.annotate(r["label"], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#191919")
        ax.set_title(f"Validation {metric} per epoch ({better})", loc="left", fontsize=10, color="#191919")
        ax.set_xlabel("Epoch", fontsize=8, color="#666666")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel(metric, fontsize=8, color="#666666")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c2c2c2")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.margins(x=0.08)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"curve_{metric}.png"))
        plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []
    for name, data, ckpt_dir, log_dir, label in DATASETS:
        best = os.path.join(ckpt_dir, "best_generator.pt")
        if not os.path.exists(best):
            print(f"{name}: no best_generator.pt yet, skipped")
            continue
        G, size = load_generator(best, "cpu")
        val = PairedSketchDataset(data, "val", size, max_samples=MAX_VAL)
        metrics = evaluate(G, DataLoader(val, batch_size=8), "cpu")
        idx = [int(i * (len(val) - 1) / 7) for i in range(8)]
        sk = torch.stack([val[i][0] for i in idx]); real = torch.stack([val[i][1] for i in idx])
        with torch.no_grad():
            fake = G(sk)
        save_image(torch.cat([denorm(sk), denorm(fake), denorm(real)]),
                   os.path.join(OUT, f"{name}_comparison.png"), nrow=8, padding=4, pad_value=1)
        epochs = parse_epochs(log_dir)
        # The epoch the saved checkpoint came from: the one whose logged val L1 matches it.
        # (Not simply the lowest logged L1: on shoes, epoch 8 was overwritten before
        # best-checkpoint saving existed.)
        best_epoch = min(epochs, key=lambda e: abs(e["L1"] - metrics["L1"]))["epoch"] if epochs else None
        r = {"name": name, "label": label, "img_size": size, "val_images": len(val),
             "train_images": len(os.listdir(os.path.join(data, "train"))),
             "best": metrics, "best_epoch": best_epoch, "epochs_trained": len(epochs),
             "train_hours": round(sum(e["seconds"] for e in epochs) / 3600, 1), "epochs": epochs}
        results.append(r)
        print(f"{name}: best epoch {best_epoch}  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    lines = ["| Dataset | Size | Epochs | Best epoch | L1 ↓ | PSNR ↑ | SSIM ↑ | Train time |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        b = r["best"]
        lines.append(f"| {r['label']} | {r['img_size']} px | {r['epochs_trained']} | {r['best_epoch']} | {b['L1']:.3f} | "
                     f"{b['PSNR']:.1f} | {b['SSIM']:.3f} | {r['train_hours']} h |")
    for r in results:
        lines += ["", f"**{r['label']}, per epoch**", "", "| Epoch | lr | L1 | PSNR | SSIM |", "|---|---|---|---|---|"]
        lines += [f"| {e['epoch']} | {e['lr']:.2e} | {e['L1']:.3f} | {e['PSNR']:.1f} | {e['SSIM']:.3f} |"
                  for e in r["epochs"]]
    with open(os.path.join(OUT, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    plot_curves(results)
    print(f"wrote {OUT}/results.json, results.md, curve_L1.png, curve_SSIM.png")


if __name__ == "__main__":
    main()
