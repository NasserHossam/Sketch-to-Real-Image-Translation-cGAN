"""Paired sketch -> photo dataset for Pix2Pix.

The pix2pix datasets (edges2shoes, edges2handbags) store each pair as ONE image
of size (2W x H): the left half is the sketch/edge map (A) and the right half
is the real photo (B).
"""
import os
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class PairedSketchDataset(Dataset):
    def __init__(self, root, split="train", img_size=256, augment=None, max_samples=None):
        self.dir = os.path.join(root, split)
        self.files = sorted(f for f in os.listdir(self.dir) if f.lower().endswith(IMG_EXTS))
        if max_samples and max_samples < len(self.files):
            # Fixed-seed random subset (not the first N files): file names are sorted
            # by category in Sketchy, so the first N would cover only a few categories.
            self.files = sorted(random.Random(0).sample(self.files, max_samples))
        if not self.files:
            raise RuntimeError(f"No images found in {self.dir}")
        self.img_size = img_size
        self.augment = (split == "train") if augment is None else augment

    def __len__(self):
        return len(self.files)

    def _split_pair(self, img):
        w, h = img.size
        half = w // 2
        return img.crop((0, 0, half, h)), img.crop((half, 0, w, h))

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.dir, self.files[idx])).convert("RGB")
        sketch, photo = self._split_pair(img)

        if self.augment:
            # Standard pix2pix jitter: resize to 286, random crop 256, random flip.
            # The SAME transform is applied to both halves so they stay aligned.
            load = int(self.img_size * 286 / 256)
            sketch = TF.resize(sketch, [load, load], antialias=True)
            photo = TF.resize(photo, [load, load], antialias=True)
            i = random.randint(0, load - self.img_size)
            j = random.randint(0, load - self.img_size)
            sketch = TF.crop(sketch, i, j, self.img_size, self.img_size)
            photo = TF.crop(photo, i, j, self.img_size, self.img_size)
            if random.random() < 0.5:
                sketch, photo = TF.hflip(sketch), TF.hflip(photo)
        else:
            sketch = TF.resize(sketch, [self.img_size, self.img_size], antialias=True)
            photo = TF.resize(photo, [self.img_size, self.img_size], antialias=True)

        # [0,1] -> [-1,1] to match the generator's tanh output
        sketch = TF.normalize(TF.to_tensor(sketch), [0.5] * 3, [0.5] * 3)
        photo = TF.normalize(TF.to_tensor(photo), [0.5] * 3, [0.5] * 3)
        return sketch, photo


def denorm(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> [0,1]"""
    return (x.clamp(-1, 1) + 1) / 2
