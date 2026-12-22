"""Build notebooks/experiment_upsampling_kaggle.ipynb: the checkerboard experiment on a Kaggle GPU.

Trains Pix2Pix twice on the same data with identical settings, once with transposed-conv
upsampling (the paper) and once with resize-conv, then runs tools/compare_upsampling.py.
Run it from the command line with:  python tools/kaggle_run.py push upsampling

Re-run this builder after changing src/ or tools/compare_upsampling.py.
"""
import argparse
import json
import os

_p = argparse.ArgumentParser()
_p.add_argument("--seed", type=int, default=None, help="repeat the experiment with a fixed training seed")
SEED = _p.parse_args().seed
SEED_ARG = "" if SEED is None else f" --seed {SEED}"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FILES = ["dataset.py", "models.py", "evaluate.py", "train.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Pix2Pix upsampling experiment: transposed conv vs resize-conv

The paper's U-Net upsamples with 4x4 stride-2 transposed convolutions, which leave a checkerboard
pattern. This notebook trains the model twice with identical data, settings and
schedule, changing only the upsampling layer, and compares L1, PSNR, SSIM, a checkerboard score,
FID and LPIPS on the same validation images.

Needs **GPU** and **Internet** enabled. Output (in `/kaggle/working`): both best generators,
both training logs, and `comparison/` with `results.md`, `results.json`, `examples.png`, `zoom.png`.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## 1. Settings"),
    code("""
DATASET = "edges2handbags"   # where the checkerboard is strongest
IMG_SIZE = 256
EPOCHS = 15
DECAY_START = 8
BATCH_SIZE = 4
MAX_SAMPLES = 10000          # same fixed random subset for both runs
MAX_VAL = 200
"""),
    code("""
import os
PROJECT, WORK = "/tmp/project", "/kaggle/working"
for d in ("src", "tools", "data"):
    os.makedirs(f"{PROJECT}/{d}", exist_ok=True)
os.chdir(PROJECT)
!pip -q install torch-fidelity
"""),
    md("## 2. Project code (same as the GitHub repository)"),
]
for name in SRC_FILES:
    with open(os.path.join(ROOT, "src", name), encoding="utf-8") as f:
        cells.append(code(f"%%writefile /tmp/project/src/{name}\n" + f.read()))
with open(os.path.join(ROOT, "tools", "compare_upsampling.py"), encoding="utf-8") as f:
    cells.append(code("%%writefile /tmp/project/tools/compare_upsampling.py\n" + f.read()))

cells += [
    md("## 3. Dataset"),
    code("""
if not os.path.isdir(f"data/{DATASET}/train"):
    !wget -q -O - http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/{DATASET}.tar.gz | tar -xz -C data
print("train:", len(os.listdir(f"data/{DATASET}/train")), " val:", len(os.listdir(f"data/{DATASET}/val")))
"""),
    md("## 4. Train both variants"),
    code("""
for mode in ("deconv", "resize"):
    out = f"{WORK}/{mode}"
    os.makedirs(out, exist_ok=True)
    print(f"===== {mode} =====", flush=True)
    !python src/train.py --data_root data/{DATASET} --img_size {IMG_SIZE} --epochs {EPOCHS} \\
        --decay_start {DECAY_START} --batch_size {BATCH_SIZE} --max_samples {MAX_SAMPLES} --max_val {MAX_VAL} \\
        --num_workers 4 --upsample {mode}""" + SEED_ARG + """ --ckpt_dir "{out}" --out_dir "{out}" 2>&1 \\
        | tee "{out}/train_log.txt" | grep --line-buffered -E "Device|upsampling|Train:|done in|Best|Error|Traceback"
"""),
    md("## 5. Compare"),
    code("""
!python tools/compare_upsampling.py --data_root data/{DATASET} --deconv "{WORK}/deconv/best_generator.pt" \\
    --resize "{WORK}/resize/best_generator.pt" --max_val {MAX_VAL} --extra --out "{WORK}/comparison"
print(open(f"{WORK}/comparison/results.md").read())
from IPython.display import Image, display
display(Image(f"{WORK}/comparison/examples.png")); display(Image(f"{WORK}/comparison/zoom.png"))
"""),
    md("## 6. Keep the Output small (drop resume-only files)"),
    code("""
for mode in ("deconv", "resize"):
    for f in ("last.pt", "generator.pt"):
        p = f"{WORK}/{mode}/{f}"
        if os.path.exists(p):
            os.remove(p)
!du -sh {WORK}/*
"""),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
    "nbformat": 4, "nbformat_minor": 4,
}
out = os.path.join(ROOT, "notebooks",
                   "experiment_upsampling_kaggle" + ("" if SEED is None else f"_seed{SEED}") + ".ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", out)
