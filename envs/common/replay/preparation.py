"""Freeze visual/contact reconstruction once and reuse it across physics trials."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

from envs.common.config import REPO
from .observations import write_json


ARTIFACTS = ('observations.npz', 'observation_report.json', 'layout_estimate.json',
             'contact_reconstruction.npz', 'contact_correction.npz', 'contact_report.json', 'camera_calibration.json')
GEOMETRY_CODE = ('envs/common/replay/observations.py', 'envs/common/replay/preparation.py',
                 'envs/common/recording.py', 'envs/common/expert/policy.py',
                 'envs/common/recorded_motion.py', 'envs/common/replay/cameras.py', 'envs/close_laptop/contact.py',
                 'envs/peg_insertion/real_replay/reconstruct.py',
                 'envs/peg_insertion/real_replay/refine.py')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def portable_config(cfg):
    cfg = copy.deepcopy(cfg)
    base = Path(cfg['_source_config']).parent
    cfg.setdefault('environment', {})['table'] = cfg['table']
    if 'source' in cfg:
        cfg['source'] = str((base/cfg['source']).resolve())
    replay = cfg.get('replay', {})
    if 'source' in replay:
        replay['source'] = str((base/replay['source']).resolve())
    if cfg['task_name'] == 'close_laptop':
        cfg['episodes'] = {cfg['episode']: {}}
    cfg.pop('_source_config', None)
    return cfg


def geometry_signature(cfg):
    cfg = portable_config(cfg)
    cfg.pop('physics', None)
    for key in ('prepared_observations', 'frozen'):
        cfg.get('replay', {}).pop(key, None)
    if not cfg.get('replay'):
        cfg.pop('replay', None)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def save_preparation(cfg, source, out):
    write_json(out/'prepared_config.json', portable_config(cfg))
    manifest = dict(status='PREPARED', source_sha256=file_hash(source),
        geometry_signature=geometry_signature(cfg),
        artifacts={name: file_hash(out/name) for name in ARTIFACTS if (out/name).is_file()},
        code={name: file_hash(REPO/name) for name in GEOMETRY_CODE},
        stages=['visual_initial_layout', 'recorded_motion_contact_reconstruction'],
        physics_fitted=False)
    write_json(out/'preparation.json', manifest)
    return manifest


def load_preparation(cfg, source, out):
    folder = Path(cfg['replay']['prepared_observations']).resolve()
    manifest = json.loads((folder/'preparation.json').read_text())
    if manifest['status'] != 'PREPARED' or manifest['source_sha256'] != file_hash(source):
        raise ValueError('Prepared observations belong to a different recording')
    if manifest['geometry_signature'] != geometry_signature(cfg):
        raise ValueError('Layout or reconstruction settings changed; prepare the replay again')
    if any(file_hash(REPO/name) != digest for name, digest in manifest['code'].items()):
        raise ValueError('Reconstruction code changed; prepare the replay again')
    for name, digest in manifest['artifacts'].items():
        if name not in ARTIFACTS or file_hash(folder/name) != digest:
            raise ValueError('Prepared observation artifact was changed')
        shutil.copyfile(folder/name, out/name)
    with np.load(out/'observations.npz', allow_pickle=False) as obs:
        return obs['qpos_reconstructed'].copy()
