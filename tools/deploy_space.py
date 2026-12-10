"""Publish the demo (app.py) as a free Hugging Face Space.

One-time setup (by you): create a free account at https://huggingface.co, create an access token
with "write" permission (Settings -> Access Tokens), then log in on this machine:

    hf auth login

Then:

    python tools/deploy_space.py [--name sketch-to-real-pix2pix]

Creates (or updates) https://huggingface.co/spaces/<your-username>/<name>. Only the demo's
files are uploaded: app.py, src/, the example sketches and a Space README. The models are not
uploaded: the Space downloads them from the GitHub v1.0 release on first use.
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
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Draw a shoe or handbag sketch, get a generated photo
---

# Sketch → Real photo with Pix2Pix

A conditional GAN (U-Net generator + PatchGAN discriminator) that turns sketches and edge maps
into photos, trained on Edges2Shoes, Edges2Handbags and Sketchy.

Code, training details and results: [{github}]({github})
"""

SPACE_REQUIREMENTS = """torch
torchvision
numpy
pillow
scikit-image
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="sketch-to-real-pix2pix", help="Space name")
    args = p.parse_args()

    from huggingface_hub import HfApi
    api = HfApi()
    user = api.whoami()["name"]  # fails with a clear message if you are not logged in
    repo_id = f"{user}/{args.name}"

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(ROOT, "app.py"), tmp)
        os.makedirs(os.path.join(tmp, "src"))
        for f in ("dataset.py", "models.py"):
            shutil.copy(os.path.join(ROOT, "src", f), os.path.join(tmp, "src", f))
        shutil.copytree(os.path.join(ROOT, "assets", "examples"), os.path.join(tmp, "assets", "examples"))
        with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
            f.write(SPACE_README.format(github=GITHUB))
        with open(os.path.join(tmp, "requirements.txt"), "w") as f:
            f.write(SPACE_REQUIREMENTS)

        api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
        api.upload_folder(folder_path=tmp, repo_id=repo_id, repo_type="space",
                          commit_message="Deploy demo from GitHub repository")
    print(f"Deployed: https://huggingface.co/spaces/{repo_id}")
    print("The first start takes a few minutes (installing PyTorch, then downloading the model).")


if __name__ == "__main__":
    main()
