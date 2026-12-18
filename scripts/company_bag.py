"""Extract both RGB streams and verify scan end timestamps against the static map."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'assets/environments/company/metadata'


def extract(bag, output):
    cams = json.loads((META / 'rig.json').read_text())
    lookup = {v['topic']: k for k, v in cams.items()}
    lidar = '/rslidar_points'
    store = get_typestore(Stores.ROS1_NOETIC)
    stamps = {key: [] for key in cams}
    ends = []
    for key in cams:
        (output / key).mkdir(parents=True, exist_ok=True)
    with Reader(bag) as reader:
        if (reader.start_time, reader.end_time) != (1796984513331727873, 1796985061778086711):
            raise ValueError('Expected the complete 20261211 full_corrected.bag')
        selected = [c for c in reader.connections if c.topic in {*lookup, lidar}]
        for c, _, raw in reader.messages(connections=selected):
            msg = store.deserialize_ros1(raw, c.msgtype)
            if c.topic == lidar:
                offset = next(f.offset for f in msg.fields if f.name == 'timestamp')
                t = np.ndarray((msg.height, msg.width), '<f8', msg.data, offset,
                               strides=(msg.row_step, msg.point_step))
                ends.append(float(t.max()))
                if len(ends) % 500 == 0:
                    print(len(ends), 'scans', flush=True)
                continue
            key = lookup[c.topic]
            cam = cams[key]
            stamp = msg.header.stamp
            time = stamp.sec + stamp.nanosec * 1e-9 + cam['offset_s']
            if (msg.width, msg.height) != (cam['width'], cam['height']) or msg.encoding not in ('rgb8', 'bgr8'):
                raise ValueError((key, msg.width, msg.height, msg.encoding))
            frame = Image.frombytes('RGB', (msg.width, msg.height), msg.data.tobytes(),
                                    'raw', msg.encoding[:3].upper(), msg.step)
            frame.save(output / key / f'{len(stamps[key]):05}.jpg', quality=95)
            stamps[key].append(time)
    track = np.loadtxt(META / 'trajectory_optimized.tum')
    # The first scan lacked full IMU coverage in the mapping run.
    if len(ends) != len(track) + 1 or not np.allclose(ends[1:], track[:, 0], atol=1e-6, rtol=0):
        raise ValueError('Scan end timestamps differ from optimized trajectory')
    for key, times in stamps.items():
        if not times or np.any(np.diff(times) <= 0):
            raise ValueError(f'Missing or unordered {key} images')
    np.savez(output / 'timestamps.npz', lidar=ends, **stamps)
    print({k: len(v) for k, v in stamps.items()}, len(ends), 'verified scans')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/validation/company/bag')
    args = parser.parse_args()
    extract(args.bag, args.output)
