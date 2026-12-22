"""Build assets/hero.png for the README from the comparison grids in outputs/final/.

    python tools/make_hero.py

Takes the first 4 examples of the 256 px shoes grid (rows: sketch / generated / real) and of the
handbags upsampling grid (rows: sketch / transposed conv / resize + conv / real; the transposed-conv
row is skipped, because the demo uses resize + conv) and lays them side by side with row labels.
"""
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILE, PAD, COLS = 256, 4, 4          # the 256 px grids have 4 px padding around each tile
LABELS = ["Sketch", "Generated", "Real photo"]
LABEL_W, GAP, TITLE_H = 190, 40, 56


def font(size, bold=False):
    for name in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def crop_columns(path, rows):
    """The first COLS columns of the given rows of a comparison grid."""
    grid = Image.open(path).convert("RGB")
    width, step = PAD + COLS * (TILE + PAD), TILE + PAD
    panel = Image.new("RGB", (width, PAD + len(rows) * step), "white")
    for i, r in enumerate(rows):
        panel.paste(grid.crop((0, PAD + r * step, width, PAD + r * step + TILE)), (0, PAD + i * step))
    return panel


def main():
    final = os.path.join(ROOT, "outputs", "final")
    panels = [("Edges2Shoes", crop_columns(os.path.join(final, "edges2shoes_256_comparison.jpg"), [0, 1, 2])),
              ("Edges2Handbags", crop_columns(os.path.join(final, "upsampling_examples.jpg"), [0, 2, 3]))]
    pw, ph = panels[0][1].size
    W = LABEL_W + len(panels) * pw + (len(panels) - 1) * GAP
    H = TITLE_H + ph
    hero = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(hero)
    for r, label in enumerate(LABELS):
        y = TITLE_H + PAD + r * (TILE + PAD) + TILE // 2
        draw.text((LABEL_W - 12, y), label, fill="#333333", font=font(28, bold=(r == 1)), anchor="rm")
    x = LABEL_W
    for title, panel in panels:
        hero.paste(panel, (x, TITLE_H))
        draw.text((x + pw // 2, TITLE_H // 2 + 2), title, fill="#1f2a44", font=font(32, bold=True), anchor="mm")
        x += pw + GAP
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    out = os.path.join(ROOT, "assets", "hero.png")
    hero.save(out, optimize=True)
    print("wrote", out, hero.size)


if __name__ == "__main__":
    main()
