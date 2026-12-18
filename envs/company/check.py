"""Validate local dependencies, survey identity and camera poses without stepping physics."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils
from scipy.spatial.transform import Rotation

from .scene import ASSET, FLOOR, META, MODEL, RIG, ROOT


def check():
    provenance = json.loads((META / 'provenance.json').read_text())
    for name, expected in provenance['sha256'].items():
        with (ASSET / name).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, name
    record = json.loads((META / 'build.json').read_text())
    for name, expected in record['sha256'].items():
        assert provenance['sha256']['metadata/' + name] == expected, name
    for name, video in record['videos'].items():
        path = ROOT / 'logs/video' / (name + '.mp4')
        if path.exists():
            with path.open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == video['sha256'], name
    instances = json.loads((META / 'instances.json').read_text())
    with np.load(META / 'world.npz') as world, np.load(META / 'semantic_map.npz') as survey:
        for key in ('xyz', 'rgb', 'object_id'):
            assert np.array_equal(world[key], survey[key]), key
        assert float(world['floor_z']) == FLOOR
        assert len(instances) == record['instances']
    path = MODEL / 'replay.usdc'
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    assert not unresolved, unresolved
    for file in [layer.realPath for layer in layers] + assets:
        assert Path(file).is_file() and Path(file).resolve().is_relative_to(ASSET), file
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageUpAxis(stage) == 'Z' and UsdGeom.GetStageMetersPerUnit(stage) == 1
    count = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
    assert count == record['boxes'] + 1, count
    for name, label in [('Workbench', 2), ('ROKAE', 1), ('Seat_002', 33), ('INS_032_Seat_002', 32)]:
        target = next(row for row in instances if row['id'] == label)['display_bbox']['center']
        obj = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Building/' + name))
        xyz = obj.ComputeLocalToWorldTransform(0).ExtractTranslation()
        np.testing.assert_allclose(xyz[:2], target[:2], atol=1e-5)
    track = np.loadtxt(META / 'trajectory_optimized.tum')
    frames = (track[:, 0] - track[0, 0]) * stage.GetTimeCodesPerSecond()
    lidar = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Lidar'))
    np.testing.assert_allclose(lidar.GetTimeSamples(), frames, atol=1e-7)
    expected = np.tile(np.eye(4), (len(track), 1, 1))
    expected[:, :3, :3] = Rotation.from_quat(track[:, 4:]).as_matrix()
    expected[:, :3, 3] = track[:, 1:4]
    for key, spec in RIG.items():
        cam = UsdGeom.Camera.Get(stage, '/World/Lidar/' + key)
        matrices = np.array([np.array(cam.ComputeLocalToWorldTransform(t)).T for t in frames])
        target = expected @ np.linalg.inv(spec['T_camera_from_lidar']) @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(matrices, target, atol=1e-6)
    print(f"Verified {len(track)} poses, {len(RIG)} cameras, {count} colliders, "
          f"{len(instances)} instances and {record['points']} survey points.")
