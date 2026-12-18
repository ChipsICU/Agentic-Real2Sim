"""Read synchronized ALOHA arrays without changing their values or dtypes."""
import numpy as np


def load_recording(path):
    import h5py
    with h5py.File(path, 'r') as source:
        result = {k: source['observations/' + k][:] for k in ('qpos', 'qvel', 'effort')}
        result['action'] = source['action'][:]
        for key in ('timestamps', 'timestamp', 'time_s', 'observations/timestamps'):
            if key in source:
                times = np.asarray(source[key][:], dtype=float).reshape(-1)
                result['time_s'] = times - times[0]
                break
        if 'base_action' in source:
            result['base_action'] = source['base_action'][:]
        image_shapes = {name: list(ds.shape) for name, ds in source['observations/images'].items()}
    n = len(result['qpos'])
    if n < 2 or any(result[k].shape != (n, 14) or not np.isfinite(result[k]).all()
                    for k in ('qpos', 'qvel', 'effort', 'action')):
        raise ValueError('Expected synchronized finite (frames, 14) ALOHA data')
    if any(shape[0] != n for shape in image_shapes.values()):
        raise ValueError('Unsynchronized images')
    if 'time_s' in result:
        t = result['time_s']
        if t.shape != (n,) or not np.isfinite(t).all() or not (np.diff(t)>0).all():
            raise ValueError('Invalid recording timestamps')
    return result, image_shapes


def recording_times(recording, control_hz):
    """Use recorded time when present; legacy ALOHA files use declared cadence."""
    expected = np.arange(len(recording['qpos'])) / control_hz
    if 'time_s' not in recording:
        return expected
    times = recording['time_s']
    # The fixed-step player must never silently warp an irregular recording.
    if not np.allclose(times, expected, atol=1e-5, rtol=0):
        raise ValueError('Recording timestamps disagree with control_hz; fixed-cadence replay would change timing')
    return times.copy()
