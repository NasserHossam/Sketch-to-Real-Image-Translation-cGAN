"""Build notebooks/train_kaggle.ipynb with the current src/*.py embedded.

Re-run after changing anything in src/ so the notebook stays in sync:
    python tools/build_kaggle_notebook.py                         # Sketchy  -> notebooks/train_kaggle.ipynb
    python tools/build_kaggle_notebook.py --dataset edges2shoes   # -> notebooks/train_kaggle_edges2shoes.ipynb
    python tools/build_kaggle_notebook.py --dataset edges2shoes --upsample resize   # -> ..._edges2shoes_resize.ipynb
"""
import argparse
import json
import os

_p = argparse.ArgumentParser()
_p.add_argument("--dataset", default="sketchy", choices=["sketchy", "edges2shoes", "edges2handbags"])
_p.add_argument("--upsample", default="deconv", choices=["deconv", "resize"])
_p.add_argument("--seed", type=int, default=None, help="repeat a run with a fixed training seed")
_args = _p.parse_args()
DATASET, UPSAMPLE, SEED = _args.dataset, _args.upsample, _args.seed
SEED_ARG = "" if SEED is None else f" --seed {SEED}"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FILES = ["dataset.py", "models.py", "evaluate.py", "train.py", "infer.py", "prepare_sketchy.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Sketch-to-Real Image Translation (Pix2Pix) — Kaggle GPU training

Trains the same Pix2Pix model as the local project on a Kaggle GPU. Default: **Sketchy at 256 px**.

**Before running** (right-hand *Settings* panel):
1. **Accelerator → GPU T4 x2** (or GPU P100). Only one GPU is used.
2. **Internet → On** (Kaggle asks for phone verification once). Needed to download the data.

Then click **Save Version → Save & Run All (Commit)**. It runs in the background for up to 12 hours,
so you can close the browser. When it finishes, open the version → **Output** and download:
- `best_generator.pt` → the trained model
- `train_log.txt` → per-epoch scores
- `epoch_*.png`, `comparison.png` → sample images

To add the results to the local project, put them in `checkpoints/sketchy/` (model) and
`outputs/sketchy/` (log and images), then run `python tools/make_results.py`.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## 1. Settings"),
    code("""
DATASET = "%s"       # "sketchy", "edges2shoes" or "edges2handbags"
IMG_SIZE = 256
UPSAMPLE = "%s"       # "deconv" (the paper) or "resize" (resize + conv, no checkerboard)
EPOCHS = 15
DECAY_START = 8           # learning rate decays linearly to ~0 after this epoch
BATCH_SIZE = 4
MAX_VAL = 200             # same validation size as the local runs
# Training images per epoch (None = all). Capped so 15 epochs fit well inside Kaggle's 12-hour limit.
MAX_SAMPLES = {"sketchy": 20000, "edges2shoes": 20000, "edges2handbags": 20000}[DATASET]
""" % (DATASET, UPSAMPLE)),
    md("## 2. Folders\nCode and data go to `/tmp` (not saved); checkpoints, logs and images go to `/kaggle/working` (saved as the notebook's Output)."),
    code("""
import os
PROJECT = "/tmp/project"
OUT_DIR = f"/kaggle/working/{DATASET}_{IMG_SIZE}px"
os.makedirs(f"{PROJECT}/src", exist_ok=True); os.makedirs(f"{PROJECT}/data", exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.chdir(PROJECT)
print("Saving results to", OUT_DIR)
"""),
    md("## 3. Project code (same as `src/` in the local project)"),
]

for name in SRC_FILES:
    with open(os.path.join(ROOT, "src", name), encoding="utf-8") as f:
        cells.append(code(f"%%writefile /tmp/project/src/{name}\n" + f.read()))

cells += [
    md("""
## 4. Download the dataset

For Sketchy, the notebook first looks for the archive in any attached Kaggle input
(*Add Input* → upload `rendered_256x256.7z`), and otherwise downloads it from the
dataset's Google Drive link. If Google Drive refuses ("too many downloads"), attach it as an input instead.
"""),
    code("""
import glob, subprocess
if DATASET in ("edges2shoes", "edges2handbags"):
    if not os.path.isdir(f"data/{DATASET}/train"):
        !wget -q -O - http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/{DATASET}.tar.gz | tar -xz -C data
elif DATASET == "sketchy" and not os.path.isdir("data/sketchy/train"):
    !pip -q install gdown py7zr
    found = glob.glob("/kaggle/input/**/rendered_256x256.7z", recursive=True)
    archive = found[0] if found else "data/rendered_256x256.7z"
    if not found:
        !gdown 0B7ISyeE8QtDdTjE1MG9Gcy1kSkE -O {archive}
    import py7zr
    # Only the aligned rendering (tx_000000000000) is needed: about a quarter of the archive.
    with py7zr.SevenZipFile(archive) as z:
        targets = [n for n in z.getnames() if "/tx_000000000000" in n]
    with py7zr.SevenZipFile(archive) as z:
        z.extract(path="data/sketchy_raw", targets=targets)
    !python src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
print("train:", len(os.listdir(f"data/{DATASET}/train")), " val:", len(os.listdir(f"data/{DATASET}/val")))
"""),
    md("## 5. Train\nThe log is saved to `train_log.txt` in the output folder. Watch the first lines for the speed (seconds per step)."),
    code("""
limit = f"--max_samples {MAX_SAMPLES}" if MAX_SAMPLES else ""
!python src/train.py --data_root data/{DATASET} --img_size {IMG_SIZE} --epochs {EPOCHS} \\
    --decay_start {DECAY_START} --batch_size {BATCH_SIZE} --max_val {MAX_VAL} --num_workers 4 --upsample {UPSAMPLE}""" + SEED_ARG + """ {limit} \\
    --ckpt_dir "{OUT_DIR}" --out_dir "{OUT_DIR}" 2>&1 | tee "{OUT_DIR}/train_log.txt" | grep --line-buffered -E "Device|Train:|done in|best|Best|Error|Traceback"
"""),
    md("## 6. Results"),
    code("""
import torch, sys
sys.path.insert(0, "src")
from torchvision.utils import save_image
from IPython.display import Image, display
from dataset import PairedSketchDataset, denorm
from models import load_generator
G, size = load_generator(f"{OUT_DIR}/best_generator.pt", "cuda")
val = PairedSketchDataset(f"data/{DATASET}", "val", size, max_samples=MAX_VAL)
idx = [int(i * (len(val) - 1) / 7) for i in range(8)]
sk = torch.stack([val[i][0] for i in idx]).cuda(); real = torch.stack([val[i][1] for i in idx])
with torch.no_grad():
    fake = G(sk).cpu()
save_image(torch.cat([denorm(sk.cpu()), denorm(fake), denorm(real)]), f"{OUT_DIR}/comparison.png", nrow=8, padding=4, pad_value=1)
display(Image(f"{OUT_DIR}/comparison.png"))
!python src/evaluate.py --data_root data/{DATASET} --weights "{OUT_DIR}/best_generator.pt" --max_val {MAX_VAL}
"""),
    md("## 7. Keep the Output small\n`last.pt` (optimizer state, used only to resume) is removed so the Output is quicker to download."),
    code("""
if os.path.exists(f"{OUT_DIR}/last.pt"):
    os.remove(f"{OUT_DIR}/last.pt")
!ls -la "{OUT_DIR}"
"""),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
    "nbformat": 4, "nbformat_minor": 4,
}
name = "train_kaggle" + ("" if DATASET == "sketchy" else f"_{DATASET}") + ("_resize" if UPSAMPLE == "resize" else "") + ("" if SEED is None else f"_seed{SEED}") + ".ipynb"
out = os.path.join(ROOT, "notebooks", name)
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", out)
