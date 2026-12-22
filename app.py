"""Interactive demo: draw (or upload) a sketch and get a generated photo.

    python app.py          # then open http://127.0.0.1:7860

Uses the trained generators from checkpoints/ if present, otherwise downloads them from the
GitHub releases: the 256 px shoes and handbags models from v2.0, the 128 px Sketchy model from v1.0.
"""
import os
import sys
import urllib.request

import gradio as gr
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from dataset import denorm  # noqa: E402
from models import load_generator  # noqa: E402

RELEASES = "https://github.com/NasserHossam/Sketch-to-Real-Image-Translation-cGAN/releases/download"
MODELS = {  # label: (release tag, release file, local checkpoint)
    "Shoes": ("v2.0", "best_generator_edges2shoes_256.pt", "checkpoints/edges2shoes_256/best_generator.pt"),
    "Handbags": ("v2.0", "best_generator_edges2handbags_256_resize.pt",
                 "checkpoints/experiments/upsampling/resize/best_generator.pt"),
    "Free-hand objects (Sketchy, experimental)": ("v1.0", "best_generator_sketchy.pt",
                                                  "checkpoints/sketchy/best_generator.pt"),
}
CACHE = os.path.join(ROOT, "weights")
_loaded = {}


def get_model(label):
    if label not in _loaded:
        tag, release_file, local = MODELS[label]
        path = os.path.join(ROOT, local)
        if not os.path.exists(path):
            path = os.path.join(CACHE, release_file)
            if not os.path.exists(path):
                os.makedirs(CACHE, exist_ok=True)
                print(f"downloading {release_file} ...")
                urllib.request.urlretrieve(f"{RELEASES}/{tag}/{release_file}", path + ".part")
                os.replace(path + ".part", path)
        _loaded[label] = load_generator(path, "cpu")
    return _loaded[label]


def to_sketch_image(value):
    """Sketchpad dict or uploaded image -> RGB PIL image with dark lines on white."""
    if value is None:
        return None
    if isinstance(value, dict):  # Sketchpad / ImageEditor value
        value = value.get("composite")
        if value is None:
            return None
    img = value if isinstance(value, Image.Image) else Image.fromarray(np.asarray(value))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    return img.convert("RGB")


def frame_drawing(img, margin=0.08):
    """Crop to the drawn strokes and centre them on a white square, like the training data
    (objects fill most of the frame). Returns None if nothing is drawn."""
    grey = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(grey < 200)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin)) + 1
    square = Image.new("RGB", (side, side), "white")
    square.paste(img.crop((x0, y0, x1, y1)), ((side - (x1 - x0)) // 2, (side - (y1 - y0)) // 2))
    return square


def thin_strokes(img, size):
    """Resize a drawing to the model's size and thin its strokes to 1 px, like the training edge
    maps; brush strokes are otherwise several pixels wide, which the models never saw."""
    from skimage.morphology import skeletonize
    small = np.asarray(TF.resize(img.convert("L"), [size, size], antialias=True))
    return Image.fromarray(np.where(skeletonize(small < 200), 0, 255).astype(np.uint8)).convert("RGB")


@torch.no_grad()
def generate(drawing, upload, label, auto_frame):
    img, drawn = to_sketch_image(upload), False
    if img is None:
        img, drawn = to_sketch_image(drawing), True
    if img is None:
        raise gr.Error("Draw a sketch or upload one first.")
    if auto_frame:
        framed = frame_drawing(img)
        if framed is None:
            raise gr.Error("The sketch is empty: draw some dark lines.")
        img = framed
    G, size = get_model(label)
    img = thin_strokes(img, size) if drawn else TF.resize(img, [size, size], antialias=True)
    x = TF.normalize(TF.to_tensor(img), [0.5] * 3, [0.5] * 3)
    out = denorm(G(x.unsqueeze(0)))[0]
    show = 256
    return (img.resize((show, show), Image.NEAREST),
            TF.to_pil_image(out).resize((show, show), Image.BICUBIC))


EXAMPLES = sorted(os.path.join(ROOT, "assets", "examples", f)
                  for f in os.listdir(os.path.join(ROOT, "assets", "examples"))) \
    if os.path.isdir(os.path.join(ROOT, "assets", "examples")) else []

with gr.Blocks(title="Sketch to Real: Pix2Pix") as demo:
    gr.Markdown(
        "# Sketch → Real photo (Pix2Pix)\n"
        "Draw a shoe or a handbag with thin black lines, or upload an edge map, then press **Generate**. "
        "Shoes and handbags use 256 × 256 px models, free-hand objects a 128 × 128 px one "
        "([code and results](https://github.com/NasserHossam/Sketch-to-Real-Image-Translation-cGAN)), "
        "so expect plausible shapes and guessed colours, not photo quality.\n\n"
        "**Best results:** the examples in the *Upload* tab, or drawings with inner details (seams, "
        "laces, straps, pockets). The models learned from detailed edge maps, so a bare outline "
        "gives only coloured edges."
    )
    with gr.Row():
        with gr.Column():
            with gr.Tab("Draw"):
                drawing = gr.Sketchpad(type="pil", canvas_size=(512, 512), label="Sketch",
                                       brush=gr.Brush(colors=["#000000"], default_size=3, color_mode="fixed"),
                                       layers=False, transforms=(),
                                       placeholder="Click the brush icon on the left, then draw")
            with gr.Tab("Upload"):
                upload = gr.Image(type="pil", label="Sketch or edge map (dark lines on white)")
                if EXAMPLES:
                    gr.Examples(EXAMPLES, inputs=upload, label="Examples from the validation set")
            label = gr.Radio(list(MODELS), value="Shoes", label="Model")
            auto_frame = gr.Checkbox(True, label="Centre and enlarge the drawing (recommended)")
            run = gr.Button("Generate", variant="primary")
        with gr.Column():
            seen = gr.Image(label="What the model sees", interactive=False)
            result = gr.Image(label="Generated photo", interactive=False)
    gr.Markdown("Tip: if both tabs have a sketch, the uploaded one is used. Clear it to use your drawing.")
    run.click(generate, [drawing, upload, label, auto_frame], [seen, result])

if __name__ == "__main__":
    demo.launch()
