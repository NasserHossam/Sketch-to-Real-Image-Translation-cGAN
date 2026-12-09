"""Convert the Sketchy Database into pix2pix-style paired images.

Sketchy stores photos and sketches separately and has several hand-drawn
sketches per photo:
    <root>/photo/tx_000000000000/<category>/<photo_id>.jpg
    <root>/sketch/tx_000000000000/<category>/<photo_id>-<n>.png
"tx_000000000000" is the rendering in which the photo and its sketches are
non-uniformly scaled to 256x256 so they line up as well as possible.

This script writes one side-by-side image (sketch | photo, 2W x H) per sketch,
the same format as edges2shoes, so the rest of the pipeline works unchanged:
    <out>/train/<category>_<photo_id>-<n>.jpg
    <out>/val/...
The split is by PHOTO, so validation photos are never seen in training.

    python src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
    python src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy --categories shoe,teapot --sketches_per_photo 2
"""
import argparse
import hashlib
import os
from collections import defaultdict

from PIL import Image
from tqdm import tqdm

RENDER = "tx_000000000000"


def find_root(src):
    """Return the folder that contains photo/ and sketch/ (the archive nests it)."""
    for dirpath, dirnames, _ in os.walk(src):
        if "photo" in dirnames and "sketch" in dirnames:
            return dirpath
    raise SystemExit(f"No folder with photo/ and sketch/ subfolders under {src}")


def to_rgb_on_white(img):
    """Sketch PNGs may have transparency; flatten onto white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, img).convert("RGB")
    return img.convert("RGB")


def is_val(category, photo_id, val_fraction):
    """Deterministic split: same photo always lands in the same split."""
    h = int(hashlib.md5(f"{category}/{photo_id}".encode()).hexdigest(), 16)
    return (h % 10_000) < val_fraction * 10_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="data/sketchy_raw", help="extracted Sketchy archive")
    p.add_argument("--out", default="data/sketchy")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--val_fraction", type=float, default=0.05)
    p.add_argument("--categories", default=None, help="comma-separated subset, e.g. shoe,teapot")
    p.add_argument("--sketches_per_photo", type=int, default=None, help="cap sketches used per photo")
    args = p.parse_args()

    root = find_root(args.src)
    photo_dir = os.path.join(root, "photo", RENDER)
    sketch_dir = os.path.join(root, "sketch", RENDER)
    categories = sorted(os.listdir(sketch_dir))
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",")}
        missing = wanted - set(categories)
        if missing:
            raise SystemExit(f"Unknown categories: {sorted(missing)}")
        categories = [c for c in categories if c in wanted]

    pairs = []  # (category, photo_id, sketch_file)
    no_photo = 0
    for cat in categories:
        photos = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(photo_dir, cat))}
        by_photo = defaultdict(list)
        for f in sorted(os.listdir(os.path.join(sketch_dir, cat))):
            if not f.lower().endswith(".png"):
                continue
            photo_id = os.path.splitext(f)[0].rsplit("-", 1)[0]
            if photo_id in photos:
                by_photo[photo_id].append(f)
            else:
                no_photo += 1
        for photo_id, sketches in by_photo.items():
            for f in sketches[: args.sketches_per_photo]:
                pairs.append((cat, photo_id, photos[photo_id], f))

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, split), exist_ok=True)
    counts = {"train": 0, "val": 0}
    for cat, photo_id, photo_file, sketch_file in tqdm(pairs, desc="Writing pairs"):
        split = "val" if is_val(cat, photo_id, args.val_fraction) else "train"
        sk = to_rgb_on_white(Image.open(os.path.join(sketch_dir, cat, sketch_file)))
        ph = Image.open(os.path.join(photo_dir, cat, photo_file)).convert("RGB")
        sk = sk.resize((args.size, args.size), Image.BICUBIC)
        ph = ph.resize((args.size, args.size), Image.BICUBIC)
        pair = Image.new("RGB", (args.size * 2, args.size), "white")
        pair.paste(sk, (0, 0))
        pair.paste(ph, (args.size, 0))
        name = f"{cat}_{os.path.splitext(sketch_file)[0]}.jpg"
        pair.save(os.path.join(args.out, split, name), quality=95)
        counts[split] += 1

    print(f"Categories: {len(categories)}  pairs: train {counts['train']}, val {counts['val']}"
          + (f"  (skipped {no_photo} sketches with no matching photo)" if no_photo else ""))


if __name__ == "__main__":
    main()
