"""Pair the real and RTX images at each scan end. Requires OpenCV and ffmpeg."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'assets/environments/company/metadata'
CAMERAS = ('top', 'base')


def nearest(stamps, times):
    right = stamps.searchsorted(times).clip(0, len(stamps) - 1)
    left = np.maximum(right - 1, 0)
    ids = np.where(abs(stamps[right] - times) < abs(stamps[left] - times), right, left)
    return ids, stamps[ids] - times


def label(canvas, text, x, y, color=(233, 236, 238)):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .63, color, 1, cv2.LINE_AA)


def read(path):
    frame = cv2.imread(str(path))
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError(f'Expected 640x480 RGB at {path}')
    return frame


def compare(folder):
    track = np.loadtxt(META / 'trajectory_optimized.tum')
    times = track[:, 0]
    with np.load(folder / 'bag/timestamps.npz') as stamps:
        if not np.allclose(stamps['lidar'][1:], times, atol=1e-6, rtol=0):
            raise ValueError('Mismatched recording')
        pairs = {k: nearest(stamps[k], times) for k in CAMERAS}
    rate = (len(times) - 1) / np.ptp(times)
    cmd = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '1280x1080', '-r', str(rate), '-i', '-', '-vcodec', 'libx264',
           '-threads', '6', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', str(folder / 'comparison.mp4')]
    canvas = np.empty((1080, 1280, 3), dtype=np.uint8)
    low = {k: [] for k in CAMERAS}
    sheet = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process, (folder / 'frames.csv').open('w') as stream:
        csvout = csv.writer(stream)
        csvout.writerow(['index', 'time_s', 'map_x', 'map_y', 'top_frame', 'top_dt_ms',
                         'top_mean', 'base_frame', 'base_dt_ms', 'base_mean'])
        for i, stamp in enumerate(times):
            sec = stamp - times[0]
            row = [i, round(sec, 6), *track[i, 1:3]]
            canvas[:] = (38, 27, 18)
            label(canvas, f'Company    /    {sec:07.2f} s      #{i:04}       Map XY    {track[i,1]:.2f}, {track[i,2]:.2f} m', 16, 27)
            cv2.line(canvas, (0, 39), (round(1279 * i / (len(times) - 1)), 39), (144, 209, 90), 3)
            for k, y in zip(CAMERAS, (80, 600)):
                j, dt = (v[i] for v in pairs[k])
                valid = abs(dt) <= .05
                if valid:
                    canvas[y:y+480, :640] = read(folder / 'bag' / k / f'{j:05}.jpg')
                real = f'RGB    {dt * 1000:+.1f} ms' if valid else 'No RGB within 50 ms'
                label(canvas, f'{k.upper()}     /     Bag     {real}', 16, y - 12)
                label(canvas, f'{k.upper()}     /     Isaac Sim', 656, y - 12, (144, 225, 138))
                sim = read(folder / 'sim' / k / f'{i:05}.jpg')
                mean = float(sim.mean())
                if mean < 10:
                    low[k].append(i)
                row.extend([j if valid else '', round(dt * 1000, 3), round(mean, 3)])
                canvas[y:y+480, 640:] = sim
            if i in (30, 250, 810, 1020, 1950, 2350, 3150, 4000, 5100):
                sheet.append(cv2.resize(canvas[40:560], (640, 260), interpolation=cv2.INTER_AREA))
            csvout.writerow(row)
            process.stdin.write(canvas.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError('ffmpeg failed')
    cv2.imwrite(str(folder / 'comparison.jpg'), np.vstack([np.hstack(sheet[n:n+3]) for n in range(0, 9, 3)]))
    report = dict(poses=len(track), duration_s=np.ptp(times), path_m=np.linalg.norm(np.diff(track[:, 1:4], axis=0), axis=1).sum(),
                  dark_frames=low, cameras={})
    for k, (_, dt) in pairs.items():
        report['cameras'][k] = dict(unpaired=np.flatnonzero(abs(dt) > .05).tolist(),
                                    p95_ms=np.percentile(abs(dt) * 1000, 95))
    (folder / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT / 'data/validation/company')
    compare(parser.parse_args().folder)
