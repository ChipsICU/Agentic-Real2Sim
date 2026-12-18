"""Deterministic PBR surface maps; no photographed shadows baked into lighting."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1] / 'assets/environments'
OUT = ROOT / 'lab_room/model/textures'


def noise(rng, size, small, blur=0):
    img = Image.fromarray(np.uint8(rng.random((small, small)) * 255)).resize((size, size), Image.Resampling.BICUBIC)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(img, dtype=float) / 255 - 0.5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)
    n = 1024
    fine, broad = noise(rng, n, n), noise(rng, n, 24)
    # Original table wear is retained; chroma is matched to the reference's dark green paint.
    table = np.asarray(Image.open(ROOT / 'workbench/model/textures/tabletop_color.png').convert('RGB'), dtype=float)
    lum = table.mean(axis=2, keepdims=True)
    table = (table * 0.62 + lum * 0.38) * np.array([0.94, 0.80, 0.78])
    Image.fromarray(np.uint8(np.clip(table, 0, 255))).save(OUT / 'table_color.png')
    Image.fromarray(np.uint8(np.clip(160 + np.asarray(Image.fromarray(np.uint8(np.clip(lum[:,:,0],0,255))).resize((n,n))) * 0.16 + fine * 16, 0, 255))).save(OUT / 'table_roughness.png')
    tile = np.array([179, 177, 173]) + broad[...,None] * 2 + fine[...,None] * 1.5
    Image.fromarray(np.uint8(np.clip(tile, 0, 255))).save(OUT / 'tile_color.png')
    # Subtle pores and grain in the pale veneer, not broad painted stripes.
    y, x = np.mgrid[:n,:n]
    grain = np.sin(x * .15 + noise(rng,n,16)*10) * 2.8 + noise(rng,n,128) * 8
    wood = np.array([181,168,137]) + grain[...,None] + fine[...,None] * 2
    Image.fromarray(np.uint8(np.clip(wood,0,255))).save(OUT / 'wood_color.png')
    weave = ((x%4==0) | (y%4==0)) * 3
    fabric = np.array([48,48,47]) + fine[...,None]*9 + broad[...,None]*4 + weave[...,None]
    Image.fromarray(np.uint8(np.clip(fabric,0,255))).save(OUT / 'fabric_color.png')


if __name__ == '__main__':
    main()
