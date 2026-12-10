"""Build notebooks/train_colab.ipynb with the current src/*.py embedded.

Re-run after changing anything in src/ so the notebook stays in sync:
    python tools/build_colab_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FILES = ["dataset.py", "models.py", "evaluate.py", "train.py", "infer.py", "prepare_sketchy.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# Sketch-to-Real Image Translation (Pix2Pix) — 256 px GPU training

Trains the same Pix2Pix model as the local project, at the full 256 px resolution on a Colab GPU.

**Before running:** *Runtime → Change runtime type → T4 GPU*. Then *Runtime → Run all*.

- Checkpoints and sample images are saved to **Google Drive** (`MyDrive/pix2pix/<dataset>_<size>px`),
  so if Colab disconnects, just run all cells again: training resumes from the last finished epoch.
- `best_generator.pt` in that folder is the model to download and use locally
  (`python src/infer.py --weights best_generator.pt --input my_sketch.png`).

**Upsampling experiment.** Run the notebook twice on the same dataset, once with
`UPSAMPLE = "deconv"` (the paper's transposed convolutions) and once with `UPSAMPLE = "resize"`
(resize + convolution). Everything else is identical. The last cell then compares the two runs:
metrics including FID, LPIPS and a checkerboard-artefact score, plus example and zoom grids.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    md("## 1. Settings"),
    code("""
DATASET = "edges2shoes"   # "edges2shoes", "edges2handbags" or "sketchy"
IMG_SIZE = 256
EPOCHS = 15
DECAY_START = 8           # learning rate decays linearly to ~0 after this epoch
BATCH_SIZE = 4
UPSAMPLE = "deconv"       # "deconv" (paper) or "resize" (resize + conv, against checkerboard artefacts)
# Limit training images per epoch (None = all). Handbags has ~138k pairs, so cap it to keep epochs short.
MAX_SAMPLES = {"edges2shoes": None, "edges2handbags": 50000, "sketchy": None}[DATASET]
"""),
    md("## 2. Save checkpoints to Google Drive"),
    code("""
import os
from google.colab import drive
drive.mount("/content/drive")
RUN_DIR = f"/content/drive/MyDrive/pix2pix/{DATASET}_{IMG_SIZE}px" + ("" if UPSAMPLE == "deconv" else f"_{UPSAMPLE}")
CKPT_DIR, OUT_DIR = f"{RUN_DIR}/checkpoints", f"{RUN_DIR}/outputs"
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
print("Saving to", RUN_DIR)
"""),
    md("## 3. Project code (same as `src/` in the local project)"),
    code("!mkdir -p /content/project/src /content/project/tools /content/project/data\n"
         "%cd /content/project\n!pip -q install torch-fidelity"),
]

for name in SRC_FILES:
    with open(os.path.join(ROOT, "src", name), encoding="utf-8") as f:
        cells.append(code(f"%%writefile src/{name}\n" + f.read()))
with open(os.path.join(ROOT, "tools", "compare_upsampling.py"), encoding="utf-8") as f:
    cells.append(code("%%writefile tools/compare_upsampling.py\n" + f.read()))

cells += [
    md("## 4. Download the dataset"),
    code("""
import os
if DATASET in ("edges2shoes", "edges2handbags"):
    if not os.path.isdir(f"data/{DATASET}/train"):
        !wget -q --show-progress -O - http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/{DATASET}.tar.gz | tar -xz -C data
elif DATASET == "sketchy":
    if not os.path.isdir("data/sketchy/train"):
        !pip -q install gdown py7zr
        !gdown 0B7ISyeE8QtDdTjE1MG9Gcy1kSkE -O data/rendered_256x256.7z
        !py7zr x data/rendered_256x256.7z data/sketchy_raw
        !python src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
print("train:", len(os.listdir(f"data/{DATASET}/train")), " val:", len(os.listdir(f"data/{DATASET}/val")))
"""),
    md("## 5. Train (resumes automatically after a disconnect)"),
    code("""
resume = f"--resume {CKPT_DIR}/last.pt" if os.path.exists(f"{CKPT_DIR}/last.pt") else ""
limit = f"--max_samples {MAX_SAMPLES}" if MAX_SAMPLES else ""
!python src/train.py --data_root data/{DATASET} --img_size {IMG_SIZE} --epochs {EPOCHS} \\
    --decay_start {DECAY_START} --batch_size {BATCH_SIZE} --num_workers 2 {limit} --upsample {UPSAMPLE} \\
    --ckpt_dir "{CKPT_DIR}" --out_dir "{OUT_DIR}" {resume}
"""),
    md("## 6. Results"),
    code("""
import glob
from IPython.display import Image, display
latest = sorted(glob.glob(f"{OUT_DIR}/epoch_*.png"))[-1]
print(latest); display(Image(latest))
!python src/evaluate.py --data_root data/{DATASET} --weights "{CKPT_DIR}/best_generator.pt" --max_val 200 --extra
"""),
    code("""
!python src/infer.py --input data/{DATASET}/val --paired --limit 8 --weights "{CKPT_DIR}/best_generator.pt" --out_dir "{OUT_DIR}/inference"
for f in sorted(glob.glob(f"{OUT_DIR}/inference/*.png"))[:8]:
    display(Image(f))
"""),
    md("## 7. Upsampling experiment: compare the two runs"),
    code("""
base = f"/content/drive/MyDrive/pix2pix/{DATASET}_{IMG_SIZE}px"
deconv, resize = f"{base}/checkpoints/best_generator.pt", f"{base}_resize/checkpoints/best_generator.pt"
if os.path.exists(deconv) and os.path.exists(resize):
    !python tools/compare_upsampling.py --data_root data/{DATASET} --deconv "{deconv}" --resize "{resize}" --extra --out "{base}_comparison"
    display(Image(f"{base}_comparison/examples.png")); display(Image(f"{base}_comparison/zoom.png"))
    print(open(f"{base}_comparison/results.md").read())
else:
    print("Train both settings first, UPSAMPLE = 'deconv' and UPSAMPLE = 'resize'. Missing:",
          [p for p in (deconv, resize) if not os.path.exists(p)])
"""),
]

nb = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0,
}
out = os.path.join(ROOT, "notebooks", "train_colab.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", out)
