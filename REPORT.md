# Sketch-to-Real Image Translation Using Conditional GANs

*Project 9 — Projects in Generative AI*

## Abstract

We build a Pix2Pix conditional GAN that turns hand-drawn sketches and edge maps into realistic
images. A U-Net generator, conditioned on the sketch, produces an image. A PatchGAN
discriminator, also conditioned on the sketch, judges whether each local patch looks real. The two
are trained with an adversarial loss plus an L1 reconstruction loss. We train on three paired
datasets (Edges2Shoes, Edges2Handbags and the Sketchy Database) at 128 × 128 pixels on a laptop
CPU, and provide a Colab notebook for 256 × 256 training on a GPU. On Edges2Shoes the best model
reaches **L1 0.083, PSNR 15.0 dB and SSIM 0.733** on 200 validation images, and on
Edges2Handbags **L1 0.112, PSNR 13.5 dB and SSIM 0.627**. The models reproduce the sketch's
structure faithfully but have to guess colours, which the sketch does not contain. On Sketchy,
whose free-hand sketches only loosely match their photos, the same setup reaches only
**L1 0.239, PSNR 10.8 dB and SSIM 0.204**. It places the object where it is drawn but does not
produce a realistic photo, which shows the limit of Pix2Pix's pixel-alignment assumption.

## 1. Problem

Given a sketch *x*, generate a photo-realistic image *y* that keeps the sketch's structure
(outline, parts, proportions) and adds plausible colour, texture and shading. This is
**image-to-image translation**. Because the training data is *paired* (each sketch comes with
the photo it was made from), the model can be supervised directly as well as adversarially.

## 2. Method

### 2.1 Pix2Pix conditional GAN

| Part | Design |
|---|---|
| **Generator G(x)** | U-Net encoder–decoder. Each encoder level is a 4×4 stride-2 conv + BatchNorm + LeakyReLU(0.2), halving the image down to a 1×1 bottleneck. The decoder mirrors it with transposed convs + BatchNorm + ReLU. **Skip connections** concatenate each encoder level onto the matching decoder level, so the sketch's lines reach the output directly. Dropout 0.5 on the three innermost decoder levels, tanh output. Depth = log₂(image size): 7 levels at 128 px (41.8 M parameters), 8 at 256 px (54.4 M). |
| **Discriminator D(x, y)** | 70 × 70 **PatchGAN** (2.8 M parameters). Sees the sketch and an image concatenated on the channel axis (6 channels) and outputs a grid of real/fake logits, each judging one 70 × 70 patch: 14 × 14 at 128 px, 30 × 30 at 256 px. Judging local patches pushes G towards sharp, realistic texture. |
| **Initialisation** | Weights ~ N(0, 0.02), as in the Pix2Pix paper. |

### 2.2 Losses

Discriminator (real pairs → 1, generated pairs → 0):

  L_D = ½ · [ BCE(D(x, y), 1) + BCE(D(x, G(x)), 0) ]

Generator (fool D, and stay close to the real photo):

  L_G = BCE(D(x, G(x)), 1) + λ · ‖y − G(x)‖₁,  λ = 100

The **L1 term** makes the output follow the sketch's structure and the photo's overall colours.
The **adversarial term** adds the high-frequency detail that L1 alone blurs away.

### 2.3 Training details

| Setting | Value |
|---|---|
| Optimiser | Adam, lr 2 × 10⁻⁴, β = (0.5, 0.999), for both G and D |
| Learning-rate schedule | constant, then **linear decay** towards 0 over the remaining epochs (Pix2Pix schedule) |
| Batch size | 4 |
| Augmentation | resize to 1.12 × size, random crop back to size, random horizontal flip. The *same* crop and flip are applied to sketch and photo so they stay aligned |
| Normalisation | images scaled to [−1, 1] |
| Model selection | after every epoch, G is scored on the validation set and the epoch with the lowest **validation L1** is kept (`best_generator.pt`) |

### 2.4 Evaluation

On each dataset's validation split (200 images), comparing generated and real photos:
**L1** (mean absolute error, lower is better), **PSNR** (dB, higher is better) and **SSIM**
(structural similarity, 0–1, higher is better). These measure pixel and structural fidelity, not
realism (see §6).

## 3. Datasets

All three are converted to the same format: one image per pair, sketch on the left and photo on
the right.

| Dataset | Content | Pairs available | Used for training (local) | Validation |
|---|---|---|---|---|
| **Edges2Shoes** | Zappos shoe photos with automatically extracted (HED) edge maps | 49,825 train / 200 val | 5,000 (fixed random subset) | official 200 |
| **Edges2Handbags** | Amazon handbag photos with HED edge maps | 75,808 train* | 5,000 (fixed random subset) | 200 held out from train* |
| **Sketchy** | Hand-drawn sketches by people, of ImageNet-style photos, 125 categories | 71,810 train / 3,671 val | 5,000 (fixed random subset) | fixed random 200 of the 3,671 |

\* The official 8.6 GB Edges2Handbags download broke after 76,009 of about 138,000 training pairs,
before the official validation folder. One truncated image was removed and 200 random pairs were
moved out of `train/` into `val/` (seeded, no overlap). The Colab notebook uses the complete
official set.

**Preparing Sketchy** (`src/prepare_sketchy.py`): Sketchy stores photos and sketches separately,
with about 6 sketches per photo on average (75,481 sketches of 12,500 photos). We use the `tx_000000000000` rendering, where photo and sketch
are scaled to 256 × 256 so they line up as well as possible. Each sketch is paired with its photo
(transparent sketch backgrounds flattened to white). The train/validation split is made **by
photo** with a hash of its ID, so no validation photo is ever seen in training (checked: 0
overlap).

## 4. Experimental setup

| | Local runs (reported here) | GPU notebook (`notebooks/train_colab.ipynb`) |
|---|---|---|
| Hardware | Intel i7-6700HQ CPU, no CUDA GPU | Colab T4 GPU |
| Resolution | 128 × 128 | 256 × 256 |
| Training images | 5,000 per dataset | full dataset (handbags capped at 50,000) |
| Epochs | Shoes 20 (15 at constant lr + 5 with decay); Handbags and Sketchy 15 (decay after epoch 8) | 15 (decay after epoch 8) |
| Time | about 25–45 min per epoch | — |

The notebooks embed the same code and download the data themselves. The Colab one saves to Google
Drive and resumes after a disconnect. The Kaggle one (`notebooks/train_kaggle.ipynb`) runs as a
background job of up to 12 hours. All results reported here, Sketchy included, come from the
local CPU runs with identical settings, so the three datasets are directly comparable. (A 256 px
Sketchy run was submitted to Kaggle, but it waited hours for a GPU and then ended with an error, so it was not used.)

## 5. Results

### 5.1 Summary

| Dataset | Size | Epochs | Best epoch | L1 ↓ | PSNR ↑ | SSIM ↑ | Training time |
|---|---|---|---|---|---|---|---|
| Edges2Shoes | 128 px | 20 | 16 | **0.083** | **15.0** | **0.733** | 15.7 h |
| Edges2Handbags | 128 px | 15 | 13 | 0.112 | 13.5 | 0.627 | 10.4 h |
| Sketchy | 128 px | 15 | 8 | 0.239 | 10.8 | 0.204 | 9.0 h |

"Best epoch" is the checkpoint with the lowest validation L1, which is the one evaluated.
Training time counts completed epochs only. The handbags run was interrupted twice (the training
process being stopped overnight, then a crashed data-loader worker) and resumed from its
checkpoints each time, losing about 20 hours of wall-clock time but no completed epochs. Per-epoch scores for every run are in
`outputs/final/results.md`.

### 5.2 Training curves

![Validation L1 per epoch](outputs/final/curve_L1.png)

![Validation SSIM per epoch](outputs/final/curve_SSIM.png)

### 5.3 Edges2Shoes

![Edges2Shoes: sketch, generated, real](outputs/final/edges2shoes_comparison.png)

*Rows: input edge map, generated image, real photo. Validation images.*

- **Structure is reproduced faithfully.** Outlines, soles, heels, laces and stripes follow the
  edge map closely, for every shoe type (boots, heels, sneakers, flats). The background is clean
  white.
- **Common colours are mostly right.** Black, white and brown shoes come out roughly the right
  colour.
- **Unusual colours are guessed wrong.** Examples are a red striped flat and a green ankle boot.
  An edge map carries no colour, so the generator learns a plausible average. With an L1 loss
  that average tends towards brown and black.
- **Artefacts:** a faint checkerboard texture from the transposed convolutions, and some rough
  edges, expected at 128 px.

**Effect of the learning-rate decay.** During epochs 1–15 at a constant learning rate, validation
L1 swung between 0.083 and 0.289, with collapses at epochs 3, 7, 13 and 14 where the outputs
turned dark or blotchy. Adding 5 epochs of linear decay (16–20) brought the best score back
(epoch 16: L1 0.083, SSIM 0.733), but some swing remained (epoch 18: L1 0.140). Without
best-checkpoint selection, the final model (epoch 20, L1 0.101) would have been noticeably worse
than the best one.

### 5.4 Edges2Handbags

![Edges2Handbags: sketch, generated, real](outputs/final/edges2handbags_comparison.png)

*Rows: input edge map, generated image, real photo. Best model (epoch 13), validation images.*

- **Shapes are right.** Outlines, handles, straps, flaps and pockets follow the edge maps, including
  unusual ones such as the cat-face bag, whose eyes are carried over from the sketch.
- **Colours collapse to dark blue, purple and brown.** Pink, beige, leopard-print and floral bags all
  come out dark. Handbags vary far more in colour and pattern than shoes, so the "average" colour the
  L1 loss pulls towards is less often right.
- **Strong checkerboard texture.** A woven, grid-like pattern covers most bags, much more than on shoes.
  This is the transposed-convolution artefact, made visible by the large flat surfaces. Upsampling
  with resize + convolution instead of transposed convolution is the standard fix.
- **Training was unstable in the same way as shoes.** Validation L1 swung between 0.122 and 0.285
  while the learning rate was constant (epochs 1–8). Once it decayed, there was one more dip
  (epoch 10: 0.233), after which it stayed between 0.112 and 0.168 (epochs 11–15). The best epoch
  came during the decay.
- **L1 and SSIM disagree slightly.** The selected epoch 13 has the lowest L1 (0.112), but epoch 9 had a
  higher SSIM (0.646 vs 0.627). Selecting by L1 favours overall colour and brightness over structure.

### 5.5 Sketchy

![Sketchy: sketch, generated, real](outputs/final/sketchy_comparison.png)

*Rows: input sketch, generated image, real photo. Best model (epoch 8), validation images.*

- **Only the layout is learned.** The generator puts a textured blob where the object is drawn and
  a background colour around it (green for grass, grey-blue for sky), so position and rough size
  follow the sketch. The objects themselves (camel, duck, kangaroo, teapot) are not recognisable.
- **Little structure, much lower scores.** SSIM 0.204 against 0.627–0.733 on the edge-map datasets,
  and L1 more than twice as high (0.239). The lines of the sketch do not land on the edges of the
  photo, so the skip connections that make Pix2Pix sharp on shoes cannot help here.
- **Small or partial sketches give near-empty outputs.** The plane sketch (a few strokes in a large
  sky) produces an almost uniform image. This matches the photo's mean colour, which is what L1 rewards.
- **No real progress after epoch 8.** Validation L1 stayed between 0.238 and 0.289 for all 15 epochs,
  and the learning-rate decay (epochs 9–15) did not bring it lower. The limit here is the task, not
  the training length: 5,000 loosely aligned pairs over 125 categories at 128 px are too few for a
  pixel-aligned model to learn appearance per category.

## 6. Discussion

**Why shoes beat handbags, and handbags beat Sketchy.** Pix2Pix assumes that sketch and photo are
**pixel-aligned**, and it does best when the photos look alike.
- *Edges2Shoes:* edge maps are extracted from the photo itself, so they are perfectly aligned.
  The photos are product shots on white, from similar viewpoints.
- *Edges2Handbags:* also perfectly aligned, but far more varied in shape, material, pattern and
  viewpoint, so each of the 5,000 training images teaches less.
- *Sketchy:* sketches are drawn by people from memory, so they only roughly match the photo's
  outline. The photos are full scenes with backgrounds (grass, sky, tables) that the sketch does
  not show, spread over 125 categories, about 40 training images per category here.

**Colour is ambiguous.** One sketch fits many photos (a shoe can be any colour). An L1-trained
conditional GAN produces a single output per sketch, so it picks a "safe" colour. Multimodal
models such as BicycleGAN, or colour hints given as extra input, address this.

**Training instability.** Validation scores swing between epochs because generator and
discriminator keep unbalancing each other. In the logs, the discriminator loss sometimes falls
close to 0, meaning it wins easily, just before a collapse. Learning-rate decay and keeping the
best epoch reduced the impact. Spectral normalisation, a least-squares GAN loss or a lower
discriminator learning rate would likely help further.

**Limitations.**
- 128 px, 5,000 training images and 15–20 epochs on a CPU. The Pix2Pix paper trains at 256 px on
  the full data, so absolute quality here is lower.
- PSNR, SSIM and L1 reward pixel agreement with the one real photo. They penalise a realistic
  shoe in a different colour and say nothing about realism. FID or LPIPS, and a human study, would
  measure realism better.
- Handbags uses a held-out validation set rather than the official one, so its numbers are
  not directly comparable to published results.

## 7. Conclusion

A Pix2Pix conditional GAN translates sketches into realistic images while preserving their
structure. Results are strongest when sketches are aligned with the photos and the domain is
narrow (shoes: L1 0.083, SSIM 0.733), drop for a more varied domain (handbags: L1 0.112, SSIM
0.627), and largely fail for free-hand sketches of varied scenes (Sketchy: L1 0.239, SSIM 0.204),
where sketch and photo are not pixel-aligned. The two most useful training changes were the Pix2Pix
learning-rate decay and keeping the best epoch by validation L1. The next steps are 256 px GPU
training on the full datasets (the notebooks are ready), realism metrics (FID, LPIPS), a
multimodal generator for colour, and, for free-hand sketches, models that do not assume alignment
(for example a category-conditioned or unpaired approach such as CycleGAN).

## Appendix A — Reproducing the results

From the project folder, with the `.venv` environment:

```powershell
.\.venv\Scripts\python.exe src/train.py --data_root data/edges2shoes --img_size 128 --max_samples 5000 --epochs 15 --decay_start 8
.\.venv\Scripts\python.exe src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
.\.venv\Scripts\python.exe src/evaluate.py --data_root data/edges2shoes --weights checkpoints/best_generator.pt
.\.venv\Scripts\python.exe src/infer.py --input my_sketch.png --weights checkpoints/best_generator.pt
.\.venv\Scripts\python.exe tools/make_results.py
```

| File | Purpose |
|---|---|
| `src/dataset.py` | paired loader and augmentation |
| `src/models.py` | U-Net generator, PatchGAN discriminator |
| `src/train.py` | training loop, lr decay, best-checkpoint saving, resume |
| `src/evaluate.py` | L1 / PSNR / SSIM |
| `src/infer.py` | sketch → image |
| `src/prepare_sketchy.py` | Sketchy → paired images |
| `tools/make_results.py` | final metrics, comparison grids, curves |
| `tools/run_all.ps1` | crash-proof training queue |
| `notebooks/train_colab.ipynb` | 256 px GPU training on Colab |
| `notebooks/train_kaggle.ipynb` | 256 px GPU training on Kaggle |

## References

1. P. Isola, J.-Y. Zhu, T. Zhou, A. A. Efros. *Image-to-Image Translation with Conditional Adversarial Networks.* CVPR 2017.
2. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
3. P. Sangkloy, N. Burnell, C. Ham, J. Hays. *The Sketchy Database: Learning to Retrieve Badly Drawn Bunnies.* SIGGRAPH 2016.
4. A. Yu, K. Grauman. *Fine-Grained Visual Comparisons with Local Learning.* CVPR 2014 (UT Zappos50K, source of Edges2Shoes).
5. J.-Y. Zhu, P. Krähenbühl, E. Shechtman, A. A. Efros. *Generative Visual Manipulation on the Natural Image Manifold.* ECCV 2016 (source of Edges2Handbags).
6. J.-Y. Zhu et al. *Toward Multimodal Image-to-Image Translation (BicycleGAN).* NeurIPS 2017.
