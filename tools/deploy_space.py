"""Publish the in-browser demo (web/) on Hugging Face, for free.

Hugging Face hosts static Spaces for free (Gradio Spaces need a PRO subscription), so the demo runs
the models in the visitor's browser with ONNX Runtime Web:
  - the ONNX models go to a model repository:  huggingface.co/<user>/<name>
  - the web page goes to a static Space:        huggingface.co/spaces/<user>/<name>

One-time setup: a free account, a token with "write" permission, then `hf auth login`.

    python tools/export_onnx.py                  # creates exports/onnx/*.onnx
    python tools/deploy_space.py [--name sketch-to-real-pix2pix] [--skip-models]

web/app.js loads the models from huggingface.co/NasserHossam/sketch-to-real-pix2pix; if you deploy
under another account or name, change HF_BASE there first.
"""
import argparse
import os
import shutil
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB = "https://github.com/NasserHossam/Sketch-to-Real-Image-Translation-cGAN"

SPACE_README = """---
title: Sketch to Real (Pix2Pix)
emoji: ✏️
colorFrom: gray
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Draw a sketch, get a photo; Pix2Pix running in your browser
models:
  - {model_repo}
---

# Sketch → Real photo with Pix2Pix, in your browser

Draw a shoe or a handbag and a Pix2Pix generator turns it into a photo. The model runs locally in
the browser with ONNX Runtime Web; nothing is uploaded.

Code, training and results: [{github}]({github})
"""

MODEL_CARD = """---
license: mit
library_name: onnx
pipeline_tag: image-to-image
tags:
  - pix2pix
  - gan
  - conditional-gan
  - sketch-to-image
---

# Pix2Pix sketch → photo generators (ONNX)

U-Net generators from a Pix2Pix conditional GAN, exported to ONNX for in-browser use
(weights stored as float16, computation in float32). Scores on 200 validation images.

| File | Trained on | Size | Upsampling | Val L1 ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|---|---|
| `shoes.onnx` | Edges2Shoes, 20,000 pairs × 15 epochs (Kaggle GPU) | 256 px | transposed conv | 0.073 | 16.1 dB | 0.748 |
| `handbags.onnx` | Edges2Handbags, 10,000 pairs × 15 epochs (Kaggle GPU) | 256 px | resize + conv | 0.111 | 13.8 dB | 0.641 |
| `sketchy.onnx` | Sketchy, 5,000 pairs (CPU; free-hand, experimental) | 128 px | transposed conv | 0.239 | 10.8 dB | 0.204 |

Input `sketch`: float32 `[1, 3, S, S]`, dark lines on white, scaled to [-1, 1] (S = 256, or 128 for Sketchy).
Output `photo`: float32 `[1, 3, S, S]` in [-1, 1].

Live demo: https://huggingface.co/spaces/{space_repo}. Code, training and PyTorch weights: {github}
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="sketch-to-real-pix2pix")
    p.add_argument("--skip-models", action="store_true", help="only update the web page")
    args = p.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()["name"]  # fails with a clear message if you are not logged in
    model_repo, space_repo = f"{user}/{args.name}", f"{user}/{args.name}"

    if not args.skip_models:
        onnx_dir = os.path.join(ROOT, "exports", "onnx")
        files = sorted(f for f in os.listdir(onnx_dir) if f.endswith(".onnx")) if os.path.isdir(onnx_dir) else []
        if not files:
            raise SystemExit("no ONNX models found: run python tools/export_onnx.py first")
        api.create_repo(model_repo, repo_type="model", exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                shutil.copy(os.path.join(onnx_dir, f), tmp)
            with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as fh:
                fh.write(MODEL_CARD.format(space_repo=space_repo, github=GITHUB))
            api.upload_folder(folder_path=tmp, repo_id=model_repo, repo_type="model",
                              commit_message="Upload ONNX generators")
        print(f"models: https://huggingface.co/{model_repo}")

    with tempfile.TemporaryDirectory() as tmp:
        for f in ("index.html", "app.js", "style.css"):
            shutil.copy(os.path.join(ROOT, "web", f), tmp)
        shutil.copytree(os.path.join(ROOT, "web", "examples"), os.path.join(tmp, "examples"))
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(SPACE_README.format(model_repo=model_repo, github=GITHUB))
        api.create_repo(space_repo, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=space_repo, repo_type="space",
                          commit_message="Deploy in-browser demo")
    print(f"demo:   https://huggingface.co/spaces/{space_repo}")


if __name__ == "__main__":
    main()
