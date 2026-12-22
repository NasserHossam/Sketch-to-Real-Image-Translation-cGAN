"""Run the project's Kaggle notebooks from the command line.

Needs a Kaggle API key at %USERPROFILE%\\.kaggle\\kaggle.json
(kaggle.com → Settings → API → Create Legacy API Key). To use another account's key, set
KAGGLE_CONFIG_DIR to the folder holding its kaggle.json.

    python tools/kaggle_run.py push [job]       # upload as a PRIVATE notebook with GPU + internet, and start it
    python tools/kaggle_run.py status [job]     # queued / running / complete / error
    python tools/kaggle_run.py download [job]   # fetch the outputs into the project

Jobs:
    sketchy      notebooks/train_kaggle.ipynb              -> checkpoints/sketchy, outputs/sketchy
    upsampling   notebooks/experiment_upsampling_kaggle.ipynb
                 -> checkpoints/experiments/upsampling/<mode>, outputs/experiments/upsampling_edges2handbags
    shoes256     notebooks/train_kaggle_edges2shoes.ipynb  -> checkpoints/edges2shoes_256, outputs/edges2shoes_256
    shoes256_resize  notebooks/train_kaggle_edges2shoes_resize.ipynb
                 -> checkpoints/edges2shoes_256_resize, outputs/edges2shoes_256_resize
    *_seed1, *_seed2  repeats of upsampling / shoes256 / shoes256_resize with a fixed training seed
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = [sys.executable, "-m", "kaggle"]  # works even if the venv was moved to another PC
JOBS = {
    "sketchy": {"slug": "sketch-to-real-pix2pix-sketchy", "title": "Sketch-to-Real Pix2Pix Sketchy",
                "notebook": "train_kaggle.ipynb"},
    "upsampling": {"slug": "pix2pix-upsampling-experiment", "title": "Pix2Pix Upsampling Experiment",
                   "notebook": "experiment_upsampling_kaggle.ipynb"},
    "shoes256": {"slug": "sketch-to-real-pix2pix-shoes-256", "title": "Sketch-to-Real Pix2Pix Shoes 256",
                 "notebook": "train_kaggle_edges2shoes.ipynb"},
    "shoes256_resize": {"slug": "sketch-to-real-pix2pix-shoes-256-resize",
                        "title": "Sketch-to-Real Pix2Pix Shoes 256 Resize",
                        "notebook": "train_kaggle_edges2shoes_resize.ipynb"},
}
# Repeats of the upsampling comparison with a fixed training seed: upsampling_seed1, shoes256_seed1, ...
for _seed in (1, 2):
    for _job, _nb in (("upsampling", "experiment_upsampling_kaggle"), ("shoes256", "train_kaggle_edges2shoes"),
                      ("shoes256_resize", "train_kaggle_edges2shoes_resize")):
        JOBS[f"{_job}_seed{_seed}"] = {"slug": f"{JOBS[_job]['slug']}-seed{_seed}",
                                       "title": f"{JOBS[_job]['title']} Seed{_seed}",
                                       "notebook": f"{_nb}_seed{_seed}.ipynb"}


def username():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.config_values["username"]


def run(*args):
    print(">", "kaggle", *args)
    return subprocess.run([*KAGGLE, *args], check=True, text=True)


def push(job):
    user, j = username(), JOBS[job]
    push_dir = os.path.join(ROOT, "kaggle_push", job)
    os.makedirs(push_dir, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "notebooks", j["notebook"]), push_dir)
    meta = {
        "id": f"{user}/{j['slug']}", "title": j["title"], "code_file": j["notebook"],
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }
    with open(os.path.join(push_dir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    run("kernels", "push", "-p", push_dir)
    print(f"\nStarted. Watch it at https://www.kaggle.com/code/{user}/{j['slug']}")


def status(job):
    run("kernels", "status", f"{username()}/{JOBS[job]['slug']}")


def _move(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)


def download(job):
    tmp = os.path.join(ROOT, "kaggle_output", job)
    os.makedirs(tmp, exist_ok=True)
    run("kernels", "output", f"{username()}/{JOBS[job]['slug']}", "-p", tmp)
    moved = 0
    for dirpath, _, files in os.walk(tmp):
        rel = os.path.relpath(dirpath, tmp).replace("\\", "/")
        for name in files:
            src = os.path.join(dirpath, name)
            if job.startswith("shoes256"):
                run_name = job.replace("shoes256", "edges2shoes_256")
                if name == "best_generator.pt":
                    dst = os.path.join(ROOT, "checkpoints", run_name, name)
                elif name.endswith((".png", ".txt")):
                    dst = os.path.join(ROOT, "outputs", run_name, name)
                else:
                    continue
            elif job == "sketchy":
                if name in ("best_generator.pt", "generator.pt"):
                    dst = os.path.join(ROOT, "checkpoints", "sketchy", name)
                elif name.endswith((".png", ".txt", ".log")):
                    dst = os.path.join(ROOT, "outputs", "sketchy",
                                       "train_log_kaggle.txt" if name == "train_log.txt" else name)
                else:
                    continue
            else:  # upsampling: <mode>/... and comparison/...
                top = rel.split("/")[0]
                if name.endswith(".pt") and top in ("deconv", "resize"):
                    dst = os.path.join(ROOT, "checkpoints", "experiments", job, top, name)
                elif top == "comparison":
                    dst = os.path.join(ROOT, "outputs", "experiments", job.replace("upsampling", "upsampling_edges2handbags"), name)
                elif top in ("deconv", "resize") and name.endswith((".png", ".txt")):
                    dst = os.path.join(ROOT, "outputs", "experiments", job.replace("upsampling", "upsampling_edges2handbags"), top, name)
                else:
                    continue
            _move(src, dst)
            moved += 1
    print(f"moved {moved} files")


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    job = sys.argv[2] if len(sys.argv) > 2 else "sketchy"
    if job not in JOBS:
        raise SystemExit(f"unknown job {job!r}; choose from {list(JOBS)}")
    {"push": push, "status": status, "download": download}[action](job)
