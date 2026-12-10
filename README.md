# Sketch-to-Real Image Translation with Conditional GANs

A from-scratch PyTorch implementation of **Pix2Pix** that turns sketches and edge maps into
realistic photos, trained and compared on three datasets: **Edges2Shoes**, **Edges2Handbags** and
the free-hand **Sketchy** database.

**[▶ Try the live demo in your browser](https://huggingface.co/spaces/NasserHossam/sketch-to-real-pix2pix)**

![Sketch, generated and real images for shoes and handbags](assets/hero.png)

*Validation examples (never seen in training), 128 × 128 px. Full write-up: [REPORT.md](REPORT.md) · [REPORT.docx](REPORT.docx)*

## Try it

**[Live demo](https://huggingface.co/spaces/NasserHossam/sketch-to-real-pix2pix)**: draw a shoe or a
handbag, or pick an example, and get a generated photo. The model runs **in your browser** with
ONNX Runtime Web: nothing is uploaded, and each model (84 MB) downloads once and is then cached.
Generating takes about 0.3 s.

The demo centres the drawing and thins the strokes to 1 px, so it looks like the edge maps the
models were trained on. Drawings with inner details (seams, laces, straps) work far better than
bare outlines.

Running it yourself:

```bash
pip install -r requirements.txt
python app.py                  # Gradio version, http://127.0.0.1:7860 (models download from the v1.0 release)
python tools/export_onnx.py    # in-browser version: export the models to ONNX (exports/onnx/)
python tools/deploy_space.py   # ...and publish them plus web/ on Hugging Face (after hf auth login)
```

ONNX models: [huggingface.co/NasserHossam/sketch-to-real-pix2pix](https://huggingface.co/NasserHossam/sketch-to-real-pix2pix).

## Results

Best checkpoint per dataset, on 200 validation images. All three runs use identical settings
(128 px, 5,000 training pairs, 15–20 epochs, CPU).

| Dataset | Sketch type | L1 ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|
| Edges2Shoes | edge map, pixel-aligned | **0.083** | **15.0 dB** | **0.733** |
| Edges2Handbags | edge map, pixel-aligned | 0.112 | 13.5 dB | 0.627 |
| Sketchy | free-hand, loosely aligned | 0.239 | 10.8 dB | 0.204 |

**Findings**

- **Alignment is what Pix2Pix depends on.** On edge maps, which are traced from the photo itself,
  the U-Net's skip connections carry every line straight to the output and shapes come out right.
  On Sketchy, where people drew the object from memory, the lines do not land on the photo's
  edges. The model then learns only the layout: a blob where the object is and a background colour
  around it. SSIM falls from 0.73 to 0.20.
- **Colour is a guess.** An edge map has no colour, so the L1 loss pulls towards an average colour.
  Shoes, which are mostly black, brown or white, come out plausible. Handbags, which vary far
  more, collapse to dark blue and brown.
- **GAN training swings, so selecting the best epoch matters.** At a constant learning rate,
  validation L1 jumped between 0.083 and 0.289 from one epoch to the next. Linear learning-rate
  decay plus keeping the epoch with the lowest validation L1 recovered the best model. On shoes,
  using the last epoch instead would have been about 20% worse (L1 0.101 vs 0.083).

![Validation L1 per epoch](outputs/final/curve_L1.png)

## Experiment: removing the checkerboard artefact (in progress)

The generated images, especially handbags, carry a faint woven grid. The paper's generator
upsamples with 4 × 4 stride-2 **transposed convolutions**, whose kernels overlap unevenly between
neighbouring output pixels, and stacking 7–8 of them repeats that unevenness as a grid
([Odena et al., 2016](https://distill.pub/2016/deconv-checkerboard/)).

**Measuring it.** `src/evaluate.py` reports a **checkerboard score**. It compares the image's
power spectrum at the grid frequencies (periods of 2 and 4 pixels) with the neighbouring
frequencies. A natural photo scores about 1; a visible grid scores higher. The v1.0 models:

| Model (v1.0, transposed conv) | Checkerboard score ↓ | Real photos |
|---|---|---|
| Edges2Shoes | 2.02 | 1.09 |
| Edges2Handbags | 3.53 | 1.18 |
| Sketchy | 10.38 | 1.39 |

The ranking matches what the images show: the strong grid on handbags and Sketchy, the faint one
on shoes.

**The fix being tested.** `--upsample resize` replaces each transposed convolution with a
nearest-neighbour 2× resize followed by a 3 × 3 convolution, which covers every output pixel
evenly. Everything else stays identical. The two variants are compared on Edges2Handbags at
256 px on a GPU: [`notebooks/experiment_upsampling_kaggle.ipynb`](notebooks/experiment_upsampling_kaggle.ipynb)
trains both (`python tools/kaggle_run.py push upsampling`), and
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) can do the same on Colab. Both finish
with [`tools/compare_upsampling.py`](tools/compare_upsampling.py), which reports
L1, PSNR, SSIM, the checkerboard score, FID and LPIPS, and saves example and zoomed-in grids.
One caveat: the resize generator has fewer parameters (39.2 M vs 54.4 M at 256 px), because its
kernels are 3 × 3 instead of 4 × 4.

## Method

| Part | Design |
|---|---|
| Generator | U-Net with skip connections, depth log₂(image size): 41.8 M parameters at 128 px, dropout in the decoder |
| Discriminator | 70 × 70 PatchGAN conditioned on the sketch (6-channel input), 2.8 M parameters |
| Loss | adversarial BCE + 100 × L1 reconstruction |
| Training | Adam (2e-4, β₁ 0.5), batch 4, random jitter + flip applied identically to sketch and photo, linear lr decay, best-epoch checkpointing, resumable |
| Metrics | L1, PSNR, SSIM and checkerboard score on held-out validation images; FID and LPIPS with `--extra` |

## Quickstart

```bash
git clone <this repo> && cd <repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Use a pretrained model.** Download `best_generator_<dataset>.pt` from the
[Releases](../../releases) page, then:

```bash
python src/infer.py --input my_sketch.png --weights best_generator_edges2shoes.pt
python src/infer.py --input data/edges2shoes/val --paired --limit 16 --weights best_generator_edges2shoes.pt
```

Results are written to `outputs/inference/`. The image size is read from the weights file.

**Train your own.**

```bash
# datasets: http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/edges2shoes.tar.gz (or edges2handbags), unpack into data/
python src/train.py --data_root data/edges2shoes --img_size 128 --max_samples 5000 --epochs 15 --decay_start 8
python src/evaluate.py --data_root data/edges2shoes --weights checkpoints/best_generator.pt
python tools/make_results.py          # tables, comparison grids and curves in outputs/final/
```

Training uses a CUDA GPU automatically when one is available. For 256 px on the full datasets,
use a free GPU: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) (Google Colab, saves
to Drive and resumes after disconnects) or [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb).

**Sketchy.** Download the Sketchy Database (rendered 256 × 256 version), then pair the sketches
with their photos and split the pairs by photo, so that no validation photo is seen in training:

```bash
python src/prepare_sketchy.py --src data/sketchy_raw --out data/sketchy
```

## Project layout

```
src/
  dataset.py          paired sketch|photo loader, jitter augmentation
  models.py           U-Net generator, PatchGAN discriminator, save/load helpers
  train.py            training loop: lr decay, per-epoch validation, best checkpoint, --resume
  evaluate.py         L1 / PSNR / SSIM / checkerboard score (+ FID / LPIPS)
  infer.py            sketch -> image, single file or folder
  prepare_sketchy.py  Sketchy -> aligned pairs, split by photo
tools/
  make_results.py     final metrics, comparison grids, training curves
  compare_upsampling.py  transposed conv vs resize-conv: metrics, example and zoom grids
  make_hero.py        the README image
  report_to_docx.py   REPORT.md -> REPORT.docx
  run_all.ps1         crash-proof training queue (resumes after a crash)
  build_*_notebook.py generate the Colab / Kaggle notebooks from src/
  kaggle_run.py       push / monitor / download Kaggle runs (jobs: sketchy, upsampling)
  build_kaggle_experiment.py  generates the upsampling-experiment notebook
  export_onnx.py      exports the generators to ONNX (float16 weights) for the browser
  deploy_space.py     publishes the ONNX models and web/ on Hugging Face
web/                  in-browser demo (HTML/JS, ONNX Runtime Web)
app.py                Gradio demo: draw or upload a sketch, get a photo
notebooks/            GPU training notebooks
outputs/final/        results tables (results.md, results.json), comparison grids, curves
```

## Limitations and next steps

- Trained at 128 px on 5,000 images per dataset on a laptop CPU. The original paper uses 256 px
  and the full datasets, so its images are sharper.
- A checkerboard pattern from the transposed convolutions is visible, especially on handbags.
  The resize-convolution experiment above tests the fix.
- L1, PSNR and SSIM measure agreement with the one real photo, not realism. FID and LPIPS
  (`--extra`) measure realism, but FID on only 200 validation images is high and noisy, so it is
  only meaningful for comparing models on the same images.
- Free-hand sketches need a model that does not assume pixel alignment.

## References

- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017
- Sangkloy et al., *The Sketchy Database*, SIGGRAPH 2016
- Odena, Dumoulin, Olah, *Deconvolution and Checkerboard Artifacts*, Distill 2016
- Datasets: UT Zappos50K (Yu & Grauman, 2014) and the iGAN handbags (Zhu et al., 2016), via the Pix2Pix authors

## License

MIT. See [LICENSE](LICENSE). The datasets keep their own licences.
