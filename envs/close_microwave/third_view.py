"""Compare the external third-view recording on the unchanged HDF5 timeline."""
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path
import numpy as np


def reference_indices(count, offset, reference_count):
    if type(offset) is not int or count < 1:
        raise ValueError('Expected an integer reference offset and positive frame count')
    indices = np.arange(count) + offset
    if indices[0] < 0 or indices[-1] >= reference_count:
        raise ValueError('Reference video does not cover the entire replay')
    return indices


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,nb_frames,avg_frame_rate,duration', '-of', 'json', str(path)
    ], text=True))['streams'][0]


def compare(output, cfg):
    import cv2
    output = Path(output).resolve()
    report = json.loads((output / 'report.json').read_text())
    settings = cfg['third_view_comparison']
    source = (Path(cfg['_source_config']).parent / settings['source']).resolve()
    simulation = output / 'third_person.mp4'
    real_info, sim_info = probe(source), probe(simulation)
    fps, count = report['fps'], report['frames']
    if (report['time_warped'] or fps != settings['fps'] or
            float(Fraction(real_info['avg_frame_rate'])) != fps or
            float(Fraction(sim_info['avg_frame_rate'])) != fps or
            int(sim_info['nb_frames']) != count):
        raise ValueError('Third-view comparison requires the original, synchronized 30 Hz replay')
    offset = settings['offset_frames']
    mapping = reference_indices(count, offset, int(real_info['nb_frames']))
    focus_start, focus_end = [round(t * fps) for t in settings['focus_real_interval_s']]
    focus_mask = (mapping >= focus_start) & (mapping < focus_end)
    if not focus_mask.any():
        raise ValueError('Focus interval is outside the replay')
    readers, writers = [], []
    names = ['third_comparison', 'third_comparison_11_15']
    completed = False
    try:
        for path, filt in [
            (source, f'trim=start_frame={offset}:end_frame={offset + count},setpts=PTS-STARTPTS,scale=1280:720'),
            (simulation, 'crop=1280:720:0:0'),
        ]:
            readers.append(subprocess.Popen([
                'ffmpeg', '-v', 'error', '-i', str(path), '-vf', filt,
                '-frames:v', str(count), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'
            ], stdout=subprocess.PIPE))
        for name, size in zip(names, ['2560x720', '1920x428']):
            writers.append(subprocess.Popen([
                'ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', size, '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
                '-preset', 'fast', '-crf', str(cfg['export_quality']['crf']),
                '-pix_fmt', 'yuv420p', str(output / (name + '.partial.mp4'))
            ], stdin=subprocess.PIPE))
        for frame, real_frame in enumerate(mapping):
            images = []
            for reader in readers:
                raw = reader.stdout.read(1280 * 720 * 3)
                if len(raw) != 1280 * 720 * 3:
                    raise RuntimeError(f'Incomplete third-view frame {frame}')
                images.append(np.frombuffer(raw, np.uint8).reshape(720, 1280, 3))
            full = np.concatenate(images, axis=1)
            writers[0].stdin.write(full.tobytes())
            if focus_mask[frame]:
                crops = [cv2.resize(im[220:425, 360:820], (960, 428), interpolation=cv2.INTER_CUBIC)
                         for im in images]
                zoom = np.concatenate(crops, axis=1)
                writers[1].stdin.write(zoom.tobytes())
                if real_frame in [330, 390, 449]:
                    cv2.imwrite(str(output / 'preview' / f'third_gap_real_{real_frame:04d}.jpg'),
                                cv2.cvtColor(zoom, cv2.COLOR_RGB2BGR))
            if frame % 150 == 0:
                print(f'THIRD_COMPARE {frame}/{count}', flush=True)
        completed = True
    finally:
        for writer in writers:
            writer.stdin.close()
        for reader in readers:
            reader.stdout.close()
        processes = readers + writers
        if not completed:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
        codes = [process.wait() for process in processes]
    if any(codes):
        raise RuntimeError('Third-view decoding or encoding failed')
    checks, videos = {}, {}
    for name, expected in zip(names, [count, int(focus_mask.sum())]):
        path = output / (name + '.partial.mp4')
        stream = probe(path)
        checks[name + '_timing'] = (int(stream['nb_frames']) == expected
            and float(Fraction(stream['avg_frame_rate'])) == fps
            and abs(float(stream['duration']) - expected / fps) < .001)
        decoded = subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path),
                                  '-f', 'null', '-'], capture_output=True)
        checks[name + '_decodes'] = decoded.returncode == 0
        videos[name] = stream
    result = dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
                  source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  simulation_sha256=hashlib.sha256(simulation.read_bytes()).hexdigest(),
                  task_config_sha256=report['task_config_sha256'],
                  offset_frames=offset, offset_s=offset / fps,
                  alignment=settings['alignment_method'], fps=fps, frames=count,
                  text_overlay=False,
                  reference_first_frame=int(mapping[0]), reference_last_frame=int(mapping[-1]),
                  focus_real_interval_s=settings['focus_real_interval_s'],
                  focus_sim_interval_s=[(focus_start - offset) / fps, (focus_end - offset) / fps],
                  videos=videos)
    if result['status'] != 'PASS':
        raise RuntimeError('Third-view comparison validation failed')
    for name in names:
        (output / (name + '.partial.mp4')).replace(output / (name + '.mp4'))
    (output / 'third_comparison_report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
