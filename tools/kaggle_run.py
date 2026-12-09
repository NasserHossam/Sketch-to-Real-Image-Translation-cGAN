"""Run notebooks/train_kaggle.ipynb on Kaggle from the command line.

Needs a Kaggle API token at %USERPROFILE%\\.kaggle\\kaggle.json
(kaggle.com → Settings → API → Create New Token).

    python tools/kaggle_run.py push       # upload as a PRIVATE notebook with GPU + internet, and start it
    python tools/kaggle_run.py status     # queued / running / complete / error
    python tools/kaggle_run.py download   # fetch the outputs into checkpoints/sketchy and outputs/sketchy
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "sketch-to-real-pix2pix-sketchy"
PUSH_DIR = os.path.join(ROOT, "kaggle_push")
KAGGLE = os.path.join(ROOT, ".venv", "Scripts", "kaggle.exe")


def username():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.config_values["username"]


def run(*args):
    print(">", "kaggle", *args)
    return subprocess.run([KAGGLE, *args], check=True, text=True)


def push():
    user = username()
    os.makedirs(PUSH_DIR, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "notebooks", "train_kaggle.ipynb"), PUSH_DIR)
    meta = {
        "id": f"{user}/{SLUG}",
        "title": "Sketch-to-Real Pix2Pix Sketchy",
        "code_file": "train_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }
    with open(os.path.join(PUSH_DIR, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    run("kernels", "push", "-p", PUSH_DIR)
    print(f"\nStarted. Watch it at https://www.kaggle.com/code/{user}/{SLUG}")


def status():
    run("kernels", "status", f"{username()}/{SLUG}")


def download():
    tmp = os.path.join(ROOT, "kaggle_output")
    os.makedirs(tmp, exist_ok=True)
    run("kernels", "output", f"{username()}/{SLUG}", "-p", tmp)
    ck, out = os.path.join(ROOT, "checkpoints", "sketchy"), os.path.join(ROOT, "outputs", "sketchy")
    os.makedirs(ck, exist_ok=True); os.makedirs(out, exist_ok=True)
    moved = 0
    for dirpath, _, files in os.walk(tmp):
        for name in files:
            src = os.path.join(dirpath, name)
            if name in ("best_generator.pt", "generator.pt"):
                shutil.move(src, os.path.join(ck, name)); moved += 1
            elif name.endswith((".png", ".txt", ".log")):
                dst = "train_log_kaggle.txt" if name == "train_log.txt" else name
                shutil.move(src, os.path.join(out, dst)); moved += 1
    print(f"moved {moved} files into checkpoints/sketchy and outputs/sketchy")


if __name__ == "__main__":
    {"push": push, "status": status, "download": download}[sys.argv[1] if len(sys.argv) > 1 else "status"]()
