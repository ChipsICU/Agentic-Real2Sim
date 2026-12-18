"""Create a distant-sky card from the unobstructed real video window.

A view-dependent photographic backdrop, not a calibrated 3-D reconstruction.
No interior furniture, window frames or photographed shadows enter the texture.
"""
import argparse
import io
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=root / 'data/real/peg_insertion/videos/lab_room.mp4')
    args = parser.parse_args()
    frame = subprocess.run(['ffmpeg', '-v', 'error', '-ss', '7', '-i', str(args.video),
                            '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'],
                           check=True, capture_output=True).stdout
    # Exclude dark sash, left plant and the bottom opener from the center pane.
    source = Image.open(io.BytesIO(frame)).convert('RGB').crop((1115, 145, 1435, 427))
    source = source.resize((768, 640), Image.Resampling.LANCZOS)
    n, h = 3072, 1536
    y = np.linspace(0, 1, h)[:, None, None]
    colors = np.array([185, 204, 224]) * (1-y) + np.array([191, 189, 177]) * y
    sky = np.broadcast_to(colors, (h, n, 3)).copy()
    band = Image.new('RGB', (n, 640))
    for i in range(4):
        band.paste(source if i % 2 == 0 else source.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (i*768, 0))
    b = np.asarray(band, dtype=float)
    alpha = np.minimum(np.arange(640)/100, 1)[:, None, None]
    sky[550:1190] = sky[550:1190]*(1-alpha)+b*alpha
    bottom = np.asarray(band.resize((n, 1)), dtype=float)[0]
    for row in range(1190, h):
        t = min((row-1190)/180, 1)
        sky[row] = bottom*(1-t) + np.array([170, 172, 162])*t
    out = root / 'assets/environments/lab_room/model/textures/exterior_color.png'
    Image.fromarray(np.uint8(np.clip(sky,0,255))).filter(ImageFilter.GaussianBlur(.6)).save(out)
    print(out)


if __name__ == '__main__':
    main()
