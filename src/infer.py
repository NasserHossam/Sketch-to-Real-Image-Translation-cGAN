"""Turn a single sketch (or a folder of sketches) into realistic images.

Input can be a plain sketch image, or a paired pix2pix image (use --paired to
take only the left half).

    python src/infer.py --input my_sketch.png --weights checkpoints/generator.pt
    python src/infer.py --input data/edges2shoes/val --paired --limit 16
"""
import argparse
import os

from PIL import Image
import torch
import torchvision.transforms.functional as TF
from torchvision.utils import save_image

from dataset import denorm, IMG_EXTS
from models import load_generator


def load_sketch(path, size, paired):
    img = Image.open(path).convert("RGB")
    if paired:
        w, h = img.size
        img = img.crop((0, 0, w // 2, h))
    img = TF.resize(img, [size, size], antialias=True)
    return TF.normalize(TF.to_tensor(img), [0.5] * 3, [0.5] * 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="image file or folder")
    p.add_argument("--weights", default="checkpoints/generator.pt")
    p.add_argument("--out_dir", default="outputs/inference")
    p.add_argument("--paired", action="store_true", help="input is a side-by-side pix2pix pair")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    G, img_size = load_generator(args.weights, device)

    if os.path.isdir(args.input):
        files = sorted(os.path.join(args.input, f) for f in os.listdir(args.input)
                       if f.lower().endswith(IMG_EXTS))
    else:
        files = [args.input]
    files = files[: args.limit] if args.limit else files

    os.makedirs(args.out_dir, exist_ok=True)
    with torch.no_grad():
        for f in files:
            sketch = load_sketch(f, img_size, args.paired).unsqueeze(0).to(device)
            fake = G(sketch)
            out = os.path.join(args.out_dir, os.path.splitext(os.path.basename(f))[0] + "_result.png")
            # Saved side by side: sketch | generated
            save_image(torch.cat([denorm(sketch), denorm(fake)], dim=0), out, nrow=2)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
