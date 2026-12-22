"""Train Pix2Pix on paired sketch -> photo data.

Loss (generator):     BCE adversarial loss + lambda * L1(fake, real)
Loss (discriminator): BCE(real pair -> 1) + BCE(fake pair -> 0), halved

Example:
    python src/train.py --data_root data/edges2shoes --epochs 15 --max_samples 5000   # 128 px, CPU
    python src/train.py --data_root data/edges2shoes --epochs 15 --img_size 256      # GPU
    python src/train.py --data_root data/edges2shoes --epochs 15 --upsample resize   # no checkerboard
Continue a finished run with learning-rate decay (5 more epochs, lr -> ~0):
    python src/train.py --epochs 20 --decay_start 15 --max_samples 5000 --resume checkpoints/last.pt
Quick smoke test on CPU:
    python src/train.py --data_root data/edges2shoes --epochs 1 --max_samples 64 --max_val 8
"""
import argparse
import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import PairedSketchDataset, denorm
from models import UPSAMPLE_MODES, UNetGenerator, PatchGANDiscriminator, init_weights, save_generator
from evaluate import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data/edges2shoes")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--decay_start", type=int, default=None,
                   help="epoch after which lr decays linearly towards 0 by --epochs "
                        "(pix2pix schedule; default: halfway through --epochs)")
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--lambda_l1", type=float, default=100.0)
    p.add_argument("--img_size", type=int, default=128, help="power of two; 128 for CPU, 256 for GPU")
    p.add_argument("--upsample", choices=UPSAMPLE_MODES, default="deconv",
                   help="generator upsampling: transposed conv (paper) or resize + conv (no checkerboard)")
    p.add_argument("--max_samples", type=int, default=None, help="limit training images (for quick tests)")
    p.add_argument("--max_val", type=int, default=200, help="limit validation images")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--seed", type=int, default=None,
                   help="seed the weights, shuffling and augmentation, for repeated runs (GPU maths stays "
                        "slightly non-deterministic)")
    return p.parse_args()


def lr_factor(epoch, decay_start, total_epochs):
    """Pix2pix schedule: full lr up to decay_start, then a linear ramp down.
    epoch is 0-based; the last epoch gets 1/(n_decay+1) of the base lr, never 0."""
    n_decay = total_epochs - decay_start
    if n_decay <= 0:
        return 1.0
    return 1.0 - max(0, epoch + 1 - decay_start) / (n_decay + 1)


def main():
    args = parse_args()
    if args.decay_start is None:
        args.decay_start = args.epochs // 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)  # also seeds the data-loader workers
        print(f"Seed: {args.seed}")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    train_ds = PairedSketchDataset(args.data_root, "train", args.img_size, max_samples=args.max_samples)
    val_ds = PairedSketchDataset(args.data_root, "val", args.img_size, max_samples=args.max_val)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", drop_last=True)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    G = UNetGenerator(img_size=args.img_size, upsample=args.upsample).to(device)
    print(f"Generator upsampling: {args.upsample}")
    D = PatchGANDiscriminator().to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    adv_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    start_epoch = 0
    best_l1, best_epoch = float("inf"), None
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        if ck["args"]["img_size"] != args.img_size:
            raise SystemExit(f"Checkpoint was trained at {ck['args']['img_size']} px; pass --img_size {ck['args']['img_size']}")
        ck_up = ck["args"].get("upsample", "deconv")
        if ck_up != args.upsample:
            raise SystemExit(f"Checkpoint uses --upsample {ck_up}; pass --upsample {ck_up}")
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        opt_G.load_state_dict(ck["opt_G"]); opt_D.load_state_dict(ck["opt_D"])
        start_epoch = ck["epoch"] + 1
        # Older checkpoints did not record the best score; they start tracking afresh.
        best_l1, best_epoch = ck.get("best_l1", float("inf")), ck.get("best_epoch")
        print(f"Resumed from {args.resume} (epoch {start_epoch}, best val L1 so far: "
              f"{'none' if best_epoch is None else f'{best_l1:.4f} at epoch {best_epoch}'})")
        if best_epoch is None:
            # Checkpoint from before best-tracking existed: score the resumed model so
            # later epochs only replace best_generator.pt if they actually beat it.
            best_l1, best_epoch = evaluate(G, val_dl, device)["L1"], start_epoch
            save_generator(G, os.path.join(args.ckpt_dir, "best_generator.pt"), args.img_size)
            print(f"  Resumed model scores val L1 {best_l1:.4f} -> saved as best_generator.pt")

    fixed_sketch, fixed_photo = next(iter(val_dl))
    fixed_sketch, fixed_photo = fixed_sketch[:4].to(device), fixed_photo[:4].to(device)

    for epoch in range(start_epoch, args.epochs):
        G.train(); D.train()
        t0 = time.time()
        lr = args.lr * lr_factor(epoch, args.decay_start, args.epochs)
        for opt in (opt_G, opt_D):
            for group in opt.param_groups:
                group["lr"] = lr
        pbar = tqdm(train_dl, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, (sketch, real) in enumerate(pbar):
            sketch, real = sketch.to(device), real.to(device)
            fake = G(sketch)

            # ---- Discriminator ----
            opt_D.zero_grad()
            pred_real = D(sketch, real)
            pred_fake = D(sketch, fake.detach())
            loss_D = 0.5 * (adv_loss(pred_real, torch.ones_like(pred_real)) +
                            adv_loss(pred_fake, torch.zeros_like(pred_fake)))
            loss_D.backward()
            opt_D.step()

            # ---- Generator ----
            opt_G.zero_grad()
            pred_fake = D(sketch, fake)
            loss_G_adv = adv_loss(pred_fake, torch.ones_like(pred_fake))
            loss_G_l1 = l1_loss(fake, real) * args.lambda_l1
            loss_G = loss_G_adv + loss_G_l1
            loss_G.backward()
            opt_G.step()

            pbar.set_postfix(D=f"{loss_D.item():.3f}", G_adv=f"{loss_G_adv.item():.3f}",
                             G_L1=f"{loss_G_l1.item():.3f}")

        # ---- End of epoch: samples, metrics, checkpoint ----
        G.eval()
        with torch.no_grad():
            fake = G(fixed_sketch)
        grid = torch.cat([denorm(fixed_sketch), denorm(fake), denorm(fixed_photo)], dim=0)
        save_image(grid, os.path.join(args.out_dir, f"epoch_{epoch + 1:03d}.png"), nrow=4)

        metrics = evaluate(G, val_dl, device)
        print(f"Epoch {epoch + 1} done in {time.time() - t0:.0f}s | lr={lr:.2e} "
              + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        # GAN scores swing between epochs, so keep the best generator (lowest val L1)
        # separately from the latest one.
        if metrics["L1"] < best_l1:
            best_l1, best_epoch = metrics["L1"], epoch + 1
            save_generator(G, os.path.join(args.ckpt_dir, "best_generator.pt"), args.img_size)
            print(f"  New best val L1 {best_l1:.4f} -> saved best_generator.pt")

        ck = {"G": G.state_dict(), "D": D.state_dict(), "opt_G": opt_G.state_dict(),
              "opt_D": opt_D.state_dict(), "epoch": epoch, "args": vars(args),
              "best_l1": best_l1, "best_epoch": best_epoch}
        torch.save(ck, os.path.join(args.ckpt_dir, "last.pt"))
        save_generator(G, os.path.join(args.ckpt_dir, "generator.pt"), args.img_size)

    if best_epoch is not None:
        print(f"Best val L1 {best_l1:.4f} at epoch {best_epoch} ({os.path.join(args.ckpt_dir, 'best_generator.pt')})")


if __name__ == "__main__":
    main()
