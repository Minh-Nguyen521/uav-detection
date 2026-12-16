#!/usr/bin/env python3
"""X2: Replace fig:visdrone with a clean 2x2 collage of VisDrone val frames."""
from PIL import Image
import os

CONFIG = {
    "VAL_DIR": "../training/data/VisDrone2019-DET-val/images",
    "FILES": ["0000001_02999_d_0000005.jpg",
              "0000249_03900_d_0000011.jpg",
              "0000295_00600_d_0000024.jpg",
              "0000364_01765_d_0000782.jpg"],
    "SIZE": 700,   # per-tile long edge
    "OUT": "../images/VisDrone2019_frames.png",
}

tiles = []
for f in CONFIG["FILES"]:
    p = os.path.join(CONFIG["VAL_DIR"], f)
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = CONFIG["SIZE"] / max(w, h)
    im = im.resize((round(w * s), round(h * s))
                   if False else (CONFIG["SIZE"], round(h * CONFIG["SIZE"] / w)),
                   Image.LANCZOS)
    tiles.append(im)

th = max(t.size[1] for t in tiles)
canvas = Image.new("RGB", (CONFIG["SIZE"] * 2 + 8, th * 2 + 8), "white")
for i, t in enumerate(tiles):
    x = (i % 2) * (CONFIG["SIZE"] + 8)
    y = (i // 2) * (th + 8)
    canvas.paste(t, (x, y))
canvas.save(CONFIG["OUT"])
print("saved", CONFIG["OUT"], canvas.size)
