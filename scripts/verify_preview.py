"""Validate a short RGB-D smoke render independently of the full-episode auditor."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np
from envs.peg_insertion.expert.videos import VIEWS, probe_video


def verify(path):
    report = json.loads((path / 'report.json').read_text())
    frames = json.loads((path / 'frames.json').read_text())
    if report['status'] != 'RENDER_PREVIEW' or not frames:
        raise ValueError('Expected a nonempty preview render')
    if report['max_render_pose_error_m'] > 1e-6:
        raise ValueError('Rendered poses differ from measured physics')
    result = {}
    for name, size in VIEWS.items():
        video = path / 'videos' / (name + '.mp4')
        meta = probe_video(video)
        if (int(meta['width']), int(meta['height'])) != size or int(meta['nb_read_frames']) != len(frames):
            raise ValueError(f'Invalid video: {name}: {meta}')
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'null', '-'], check=True)
        result[name] = meta
    with zipfile.ZipFile(path / 'depth.npz') as depth:
        if depth.testzip() is not None or len(depth.namelist()) != 3 * len(frames):
            raise ValueError('Missing or corrupt depth frames')
        for name in depth.namelist():
            with depth.open(name) as file:
                values = np.load(file, allow_pickle=False)
                if values.shape != (400, 640) or not np.isfinite(values).any():
                    raise ValueError(f'Invalid depth image: {name}')
    calibration = (path / 'calibration.jsonl').read_text().splitlines()
    if len(calibration) != len(frames):
        raise ValueError('Calibration count differs from frame count')
    print(json.dumps(dict(status='PASS', frames=len(frames), videos=result), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preview', type=Path)
    verify(parser.parse_args().preview)
