"""Build assets/hero.png for the README from the comparison grids in outputs/final/.

    python tools/make_hero.py

Takes the first 4 examples of the shoes and handbags grids (rows: sketch / generated / real)
and lays them side by side with row labels.
"""
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILE, PAD, COLS = 128, 4, 4          # make_results.py saves 128 px tiles with 4 px padding
LABELS = ["Sketch", "Generated", "Real photo"]
LABEL_W, GAP, TITLE_H = 120, 24, 34


def font(size, bold=False):
    for name in (("arialbd.ttf" if bold else "arial.ttf"), "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def crop_columns(path):
    grid = Image.open(path).convert("RGB")
    return grid.crop((0, 0, PAD + COLS * (TILE + PAD), grid.height))


def main():
    panels = [("Edges2Shoes", crop_columns(os.path.join(ROOT, "outputs/final/edges2shoes_comparison.png"))),
              ("Edges2Handbags", crop_columns(os.path.join(ROOT, "outputs/final/edges2handbags_comparison.png")))]
    pw, ph = panels[0][1].size
    W = LABEL_W + len(panels) * pw + (len(panels) - 1) * GAP
    H = TITLE_H + ph
    hero = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(hero)
    for r, label in enumerate(LABELS):
        y = TITLE_H + PAD + r * (TILE + PAD) + TILE // 2
        draw.text((LABEL_W - 12, y), label, fill="#333333", font=font(17, bold=(r == 1)), anchor="rm")
    x = LABEL_W
    for title, panel in panels:
        hero.paste(panel, (x, TITLE_H))
        draw.text((x + pw // 2, TITLE_H // 2 + 2), title, fill="#1f2a44", font=font(19, bold=True), anchor="mm")
        x += pw + GAP
    os.makedirs(os.path.join(ROOT, "assets"), exist_ok=True)
    out = os.path.join(ROOT, "assets", "hero.png")
    hero.save(out, optimize=True)
    print("wrote", out, hero.size)


if __name__ == "__main__":
    main()
