"""Capstone C: invented photographs of the front of a home router. A display shows an error code; three lamps show the state.   Needs pillow and numpy."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
CODES = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
OTHERS = ["E0", "E9", "H1", "H2", "H4", "H7", "P1", "P3", "P5", "P6", "P8"]          # codes of other devices, for training; the tests use H9, H0, P0 and P9
SEG = {"E": "adefg", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "0": "abcdef", "9": "abcdfg", "H": "bcefg", "P": "abefg"}
LINE = {"a": (0, 0, 1, 0), "b": (1, 0, 1, 1), "c": (1, 1, 1, 2), "d": (0, 2, 1, 2), "e": (0, 1, 0, 2), "f": (0, 0, 0, 1), "g": (0, 1, 1, 1)}
def photo(code, r, quality="good"):
    """quality: good, blurred, dark, glare. Codes outside CODES (such as 'H9') play the part of a device that the system has never seen."""
    im = Image.new("RGB", (96, 64), tuple(int(x) for x in r.integers(20, 90, 3))); d = ImageDraw.Draw(im); x0, y0 = 22 + r.integers(-6, 7), 14 + r.integers(-4, 5); s = r.uniform(10, 13); col = [(255, 70, 60), (90, 255, 110), (120, 190, 255)][r.integers(3)]
    d.rectangle((x0 - 6, y0 - 6, x0 + 2.9 * s + 8, y0 + 2 * s + 7), fill=(8, 8, 10))
    for k, ch in enumerate(code):
        for g in SEG[ch]: a = LINE[g]; d.line([x0 + k * 1.7 * s + a[0] * s, y0 + a[1] * s, x0 + k * 1.7 * s + a[2] * s, y0 + a[3] * s], fill=col, width=3)
    for k in range(3): d.ellipse((66 + 9 * k, 46, 71 + 9 * k, 51), fill=(60, 220, 90) if r.random() < .5 else (70, 70, 70))
    im = im.rotate(r.uniform(-9, 9), resample=Image.BILINEAR, fillcolor=(40, 40, 40))
    if quality == "blurred": im = im.filter(ImageFilter.GaussianBlur(r.uniform(2.2, 3.4)))
    x = np.asarray(im, np.float32) / 255
    if quality == "dark": x = x * r.uniform(.06, .16)
    if quality == "glare": yy, xx = np.mgrid[:64, :96]; x = x + .9 * np.exp(-((xx - r.uniform(20, 60)) ** 2 + (yy - r.uniform(10, 40)) ** 2) / (2 * r.uniform(9, 15) ** 2))[..., None]
    return np.clip(x + r.normal(0, .06, x.shape), 0, 1).astype(np.float32)
def batch(n, seed, quality="good", codes=CODES): r = np.random.default_rng(seed); y = r.integers(len(codes), size=n); return np.stack([photo(codes[i], r, quality if isinstance(quality, str) else quality[r.integers(len(quality))]) for i in y]).transpose(0, 3, 1, 2), y
