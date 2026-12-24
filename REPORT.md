# Sketch-to-Real Image Translation Using Conditional GANs

*Project 9 — Projects in Generative AI*

## Abstract

We build a Pix2Pix conditional GAN that turns hand-drawn sketches and edge maps into realistic
images. A U-Net generator, conditioned on the sketch, produces an image. A PatchGAN
discriminator, also conditioned on the sketch, judges whether each local patch looks real. The two
are trained with an adversarial loss plus an L1 reconstruction loss. We first train on three paired
datasets (Edges2Shoes, Edges2Handbags and the Sketchy Database) at 128 × 128 pixels on a laptop
CPU. On 200 validation images the best models reach **L1 0.083, PSNR 15.0 dB and SSIM 0.733** on
Edges2Shoes and **L1 0.112, PSNR 13.5 dB and SSIM 0.627** on Edges2Handbags. They reproduce the sketch's
structure faithfully but have to guess colours, which the sketch does not contain. On Sketchy,
whose free-hand sketches only loosely match their photos, the same setup reaches only
**L1 0.239, PSNR 10.8 dB and SSIM 0.204**. It places the object where it is drawn but does not
produce a realistic photo, which shows the limit of Pix2Pix's pixel-alignment assumption.

We then train at 256 × 256 on a GPU. With four times the training data, the shoes model improves to
**L1 0.073, PSNR 16.1 dB and SSIM 0.748**. Finally, we test a fix for the checkerboard pattern that
the paper's transposed convolutions leave in the images. Replacing them with resize + convolution
cuts a checkerboard score by 45–72% on handbags and shoes. Over three runs per dataset,
overall quality clearly improves on handbags (mean FID 170 → 147) but is mixed on shoes (mean FID
143 → 128, while LPIPS gets worse in every run).

## 1. Problem

Given a sketch *x*, generate a photo-realistic image *y* that keeps the sketch's structure
(outline, parts, proportions) and adds plausible colour, texture and shading. This is
**image-to-image translation**. Because the training data is *paired* (each sketch comes with
the photo it was made from), the model can be supervised directly as well as adversarially.

## 2. Method

### 2.1 Pix2Pix conditional GAN

| Part | Design |
|---|---|
| **Generator G(x)** | U-Net encoder–decoder. Each encoder level is a 4×4 stride-2 conv + BatchNorm + LeakyReLU(0.2), halving the image down to a 1×1 bottleneck. The decoder mirrors it with transposed convs + BatchNorm + ReLU. **Skip connections** concatenate each encoder level onto the matching decoder level, so the sketch's lines reach the output directly. Dropout 0.5 on the three innermost decoder levels, tanh output. Depth = log₂(image size): 7 levels at 128 px (41.8 M parameters), 8 at 256 px (54.4 M). §5.7 tests a variant that upsamples with resize + conv. |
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
realism (see §6). The experiment in §5.7 adds three more:

- **Checkerboard score** (lower is better): the image's power spectrum at the grid frequencies (periods
  of 2 and 4 pixels) divided by the power at neighbouring frequencies. Real photos score about 1.1–1.4, and a
  visible grid scores higher.
- **FID** (lower is better): the distance between the feature statistics of generated and real images, a
  measure of realism. On only 200 images it is high and noisy, so it is used only to compare models on
  the same images.
- **LPIPS** (lower is better): the perceptual distance to the real photo, measured with AlexNet features.

## 3. Datasets

All three are converted to the same format: one image per pair, sketch on the left and photo on
the right.

| Dataset | Content | Pairs available | Used for training (128 px CPU runs) | Validation |
|---|---|---|---|---|
| **Edges2Shoes** | Zappos shoe photos with automatically extracted (HED) edge maps | 49,825 train / 200 val | 5,000 (fixed random subset) | official 200 |
| **Edges2Handbags** | Amazon handbag photos with HED edge maps | 75,808 train* | 5,000 (fixed random subset) | 200 held out from train* |
| **Sketchy** | Hand-drawn sketches by people, of ImageNet-style photos, 125 categories | 71,810 train / 3,671 val | 5,000 (fixed random subset) | fixed random 200 of the 3,671 |

\* The official 8.6 GB Edges2Handbags download broke after 76,009 of about 138,000 training pairs,
before the official validation folder. One truncated image was removed and 200 random pairs were
moved out of `train/` into `val/` (seeded, no overlap). The 256 px GPU runs (§5.6–5.7) downloaded the
complete official set and use its official validation images.

**Preparing Sketchy** (`src/prepare_sketchy.py`): Sketchy stores photos and sketches separately,
with about 6 sketches per photo on average (75,481 sketches of 12,500 photos). We use the `tx_000000000000` rendering, where photo and sketch
are scaled to 256 × 256 so they line up as well as possible. Each sketch is paired with its photo
(transparent sketch backgrounds flattened to white). The train/validation split is made **by
photo** with a hash of its ID, so no validation photo is ever seen in training (checked: 0
overlap).

## 4. Experimental setup

| | 128 px runs (§5.1–5.5) | 256 px runs (§5.6–5.7) |
|---|---|---|
| Hardware | Intel i7-6700HQ CPU, no CUDA GPU | Kaggle T4 GPU (free tier) |
| Resolution | 128 × 128 | 256 × 256 |
| Datasets | Shoes, Handbags, Sketchy | Shoes, Handbags |
| Training images | 5,000 per dataset | Shoes 20,000; Handbags 10,000 (fixed random subsets) |
| Epochs | Shoes 20 (15 at constant lr + 5 with decay); Handbags and Sketchy 15 (decay after epoch 8) | 15 (decay after epoch 8) |
| Time | about 25–45 min per epoch | Shoes 16–17 min per epoch; Handbags 8–10 min |

The three 128 px runs use the same model, resolution and number of training images, so the datasets
can be compared with each other. The 256 px runs use the same code, embedded in
notebooks that download the data themselves and run as Kaggle background jobs. A Colab notebook
(`notebooks/train_colab.ipynb`) is also provided. A 256 px Sketchy run was attempted on Kaggle but
failed while downloading the dataset, so Sketchy has 128 px results only.

## 5. Results

### 5.1 Summary of the 128 px runs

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
  edges, expected at 128 px. §5.7 measures and tests a fix for the checkerboard.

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
  with resize + convolution instead of transposed convolution is the standard fix, tested in §5.7.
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

### 5.6 Edges2Shoes at 256 px

The same model was trained at the paper's resolution on a GPU, with 20,000 pairs instead of 5,000.

| Edges2Shoes | Best epoch | L1 ↓ | PSNR ↑ | SSIM ↑ | Training time |
|---|---|---|---|---|---|
| 128 px, 5,000 pairs, CPU | 16 of 20 | 0.083 | 15.0 | 0.733 | 15.7 h |
| 256 px, 20,000 pairs, GPU | 15 of 15 | **0.073** | **16.1** | **0.748** | 4.0 h |

![Edges2Shoes at 256 px: sketch, generated, real](outputs/final/edges2shoes_256_comparison.jpg)

*Rows: input edge map, generated image, real photo. Validation images.*

- **Every score improves, and the images are visibly sharper.** Laces, stitching and sole texture
  now come through.
- **The cause is not isolated.** Resolution, the amount of data and the schedule changed together, so this run
  shows what a larger budget gives, not which part of it matters.
- **Colours are still guessed.** The red heel comes out tan and the yellow sneaker blue.
- **Training still swings.** Validation L1 jumped to 0.165 at epoch 11 before reaching its best value at
  epoch 15.

### 5.7 Experiment: removing the checkerboard

**Motivation.** A 4 × 4 stride-2 transposed convolution overlaps unevenly between neighbouring output
pixels, and stacking seven or eight of them leaves a grid (Odena et al., 2016). The 128 px models score 2.02
(shoes), 3.53 (handbags) and 10.38 (Sketchy) on the checkerboard measure, against 1.09, 1.18 and 1.39
for the real photos. This matches what the images show.

**Setup.** The variant replaces each transposed convolution with a nearest-neighbour 2× resize followed
by a 3 × 3 convolution, which covers every output pixel evenly. For each dataset, both versions were
trained at 256 px with the same data, schedule and settings, three times each: once without a fixed
seed, then with seeds 1 and 2. The variant has 28% fewer parameters
(39.2 M vs 54.4 M), because its kernels are smaller.

| Dataset | Upsampling | L1 ↓ | PSNR (dB) ↑ | SSIM ↑ | Checkerboard ↓ | FID ↓ | LPIPS ↓ |
|---|---|---|---|---|---|---|---|
| Handbags | Transposed conv | 0.118 (0.116–0.119) | 13.48 (13.43–13.51) | 0.623 (0.616–0.628) | 4.75 (4.08–5.78) | 170.4 (163.9–175.1) | 0.368 (0.358–0.375) |
| Handbags | Resize + conv | **0.113** (0.110–0.118) | 13.68 (13.33–13.90) | 0.637 (0.617–0.652) | **2.02** (1.60–2.24) | **146.7** (141.7–153.1) | **0.341** (0.332–0.356) |
| Shoes | Transposed conv | 0.078 (0.073–0.083) | 15.61 (15.11–16.12) | 0.742 (0.730–0.748) | 2.91 (2.82–3.09) | 142.5 (122.9–164.6) | **0.226** (0.220–0.231) |
| Shoes | Resize + conv | 0.081 (0.078–0.083) | 15.33 (15.02–15.66) | 0.744 (0.736–0.750) | **1.35** (1.27–1.50) | 128.1 (121.5–133.3) | 0.246 (0.245–0.249) |

Each cell is the mean of three runs, with the lowest and highest in brackets. **Bold** marks a variant that won in all three. The figures are from the first run.

![Handbags: sketch, transposed conv, resize + conv, real](outputs/final/upsampling_examples.jpg)

![Handbags, centre crops enlarged 4×: sketch, transposed conv, resize + conv, real](outputs/final/upsampling_zoom.png)

![Shoes: sketch, transposed conv, resize + conv, real](outputs/final/upsampling_shoes_examples.jpg)

- **The checkerboard shrinks in all six comparisons**, by 45–72% (real photos score 1.19 on
  handbags and 1.29 on shoes), with 28% fewer parameters (39.2 M vs 54.4 M).
- **Handbags improve overall.** L1, FID and LPIPS are better in all three runs, PSNR and SSIM in two.
- **Shoes are mixed.** LPIPS is worse with resize + conv in all three runs. FID is better in two, and
  L1, PSNR and SSIM change winner from run to run.
- **One run can mislead.** The first shoe run alone gave FID 123 → 130, worse with resize + conv; the
  next two gave 165 → 122 and 140 → 133.
- **Caveats.** Three runs are a small sample, and validation L1 swings widely between epochs, up to 0.37
  on handbags.

The handbag scores here should not be compared with §5.4, which used a different validation set.

### 5.8 Live demo

The models run in the browser at https://huggingface.co/spaces/NasserHossam/sketch-to-real-pix2pix,
where a visitor can draw a sketch or pick an example. They were exported to ONNX and run on the visitor's
own device, so no server is needed. Following §5.7, the demo uses the 256 px transposed-conv model for shoes and the
256 px resize + conv model for handbags. Sketchy stays at 128 px.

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
- **Training budget.** Even the 256 px runs use 10,000–20,000 pairs and 15 epochs. The Pix2Pix paper
  trains on the full datasets, so absolute quality here is lower.
- **Few runs.** The models in §5.1–5.6 were trained once each, and §5.7 has three runs per variant, so
  small differences may be noise.
- **Metrics.** PSNR, SSIM and L1 reward pixel agreement with the one real photo and penalise a realistic
  shoe in a different colour. FID and LPIPS were added for §5.7, but FID on 200 images is noisy. A
  human study would measure realism better.
- **Handbags validation set.** The 128 px handbags model is scored on held-out training images rather than the official
  validation set, so its numbers are not directly comparable to published results.

## 7. Conclusion

A Pix2Pix conditional GAN translates sketches into realistic images while preserving their
structure. Results are strongest when sketches are aligned with the photos and the domain is
narrow (shoes: L1 0.083, SSIM 0.733), drop for a more varied domain (handbags: L1 0.112, SSIM
0.627), and largely fail for free-hand sketches of varied scenes (Sketchy: L1 0.239, SSIM 0.204),
where sketch and photo are not pixel-aligned. The two most useful training changes were the Pix2Pix
learning-rate decay and keeping the best epoch by validation L1.

Training shoes at 256 px with more data improved every score (L1 0.073, SSIM 0.748). Replacing transposed
convolutions with resize + convolution cut the checkerboard score in every run on both datasets.
It improved overall quality on handbags but gave mixed results on shoes, so it is worth using where
the grid is strong rather than by default.

The next steps are more repeats of the upsampling comparison, training on the full
datasets, a multimodal generator for colour, and, for free-hand sketches, models that do not assume
alignment (for example a category-conditioned or unpaired approach such as CycleGAN).

## Appendix A — Reproducing the results

From the project folder, with the `.venv` environment:

```powershell
.\.venv\Scripts\python.exe src/train.py --data_root data/edges2shoes --img_size 128 --max_samples 5000 --epochs 15 --decay_start 8
.\.venv\Scripts\python.exe src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
.\.venv\Scripts\python.exe src/evaluate.py --data_root data/edges2shoes --weights checkpoints/best_generator.pt
.\.venv\Scripts\python.exe src/infer.py --input my_sketch.png --weights checkpoints/best_generator.pt
.\.venv\Scripts\python.exe tools/make_results.py
# 256 px on a Kaggle GPU (needs an API key); also: shoes256, shoes256_resize
.\.venv\Scripts\python.exe tools/kaggle_run.py push upsampling
```

| File | Purpose |
|---|---|
| `src/dataset.py` | paired loader and augmentation |
| `src/models.py` | U-Net generator, PatchGAN discriminator |
| `src/train.py`, `tools/run_all.ps1` | training with resume; crash-proof queue |
| `src/evaluate.py` | all metrics (FID and LPIPS with `--extra`) |
| `src/infer.py`, `src/prepare_sketchy.py` | sketch → image; Sketchy → paired images |
| `tools/make_results.py` | final metrics, comparison grids, curves |
| `notebooks/train_*.ipynb` | 256 px GPU training on Colab and Kaggle |
| `notebooks/experiment_upsampling_kaggle.ipynb` | upsampling experiment on handbags |
| `tools/compare_upsampling.py` | scores and figures for the two upsampling versions |
| `tools/kaggle_run.py` | starts Kaggle runs and downloads their results |
| `tools/export_onnx.py`, `web/` | ONNX export and the in-browser demo |

## References

1. P. Isola, J.-Y. Zhu, T. Zhou, A. A. Efros. *Image-to-Image Translation with Conditional Adversarial Networks.* CVPR 2017.
2. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
3. P. Sangkloy, N. Burnell, C. Ham, J. Hays. *The Sketchy Database: Learning to Retrieve Badly Drawn Bunnies.* SIGGRAPH 2016.
4. A. Yu, K. Grauman. *Fine-Grained Visual Comparisons with Local Learning.* CVPR 2014 (UT Zappos50K, source of Edges2Shoes).
5. J.-Y. Zhu, P. Krähenbühl, E. Shechtman, A. A. Efros. *Generative Visual Manipulation on the Natural Image Manifold.* ECCV 2016 (source of Edges2Handbags).
6. J.-Y. Zhu et al. *Toward Multimodal Image-to-Image Translation (BicycleGAN).* NeurIPS 2017.
7. A. Odena, V. Dumoulin, C. Olah. *Deconvolution and Checkerboard Artifacts.* Distill, 2016.
8. M. Heusel et al. *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID).* NeurIPS 2017.
9. R. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018.
