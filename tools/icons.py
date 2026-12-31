"""Draws the app icon: two bars and a dotted line. Our number against the betting line. Run once: python3 tools/icons.py"""
import os
from PIL import Image, ImageDraw
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site", "icons")
def draw(n, pad):
    S = 2048; im = Image.new("RGB", (S, S), "#0b0b0c"); d = ImageDraw.Draw(im); u = S * (1 - 2 * pad) / 10; x = y = S * pad
    r = u * .5; base = y + 10 * u
    d.rounded_rectangle([x + .6 * u, base - 5.6 * u, x + 4.6 * u, base - .6 * u], r, fill="#1447e6"); d.rounded_rectangle([x + 5.4 * u, base - 9.4 * u, x + 9.4 * u, base - .6 * u], r, fill="#fafafa")
    ln = base - 7.5 * u; k = .32 * u; cx = x + .6 * u + k
    while cx <= x + 4.9 * u: d.ellipse([cx - k, ln - k, cx + k, ln + k], fill="#8fb0ff"); cx += 1.12 * u
    return im.resize((n, n), Image.LANCZOS)
for name, n, pad in (("icon-180", 180, .13), ("icon-192", 192, .13), ("icon-512", 512, .13), ("icon-512-mask", 512, .2)): draw(n, pad).save(f"{OUT}/{name}.png", optimize=True)
