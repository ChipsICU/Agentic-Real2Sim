"""Preview the checked assembly with a table-fitting visual cable layout.

Recorded connector positions remain in their named local frame. Changing the
illustrated free cable route does not create new physical validation evidence.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from envs.common.config import REPO
from envs.common.object_scene import build, validate


@lru_cache(maxsize=8)
def recorded_positions(path):
    data = json.loads(Path(path).read_text())
    columns = {name: i for i, name in enumerate(data['columns'])}
    rows = np.asarray(data['samples'])
    times = rows[:, columns['time_s']] - rows[0, columns['time_s']]
    if not np.isfinite(rows).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Trajectory must contain finite values and increasing timestamps')
    return times, rows[:, [columns[key] for key in ('x', 'y', 'z')]]


def apply_state(stage, cfg, elapsed=None):
    from pxr import Gf, UsdGeom
    root = cfg['object']['prim']
    recipe = json.loads((Path(cfg['task']) / 'metadata/assembly.json').read_text())
    position = recipe['seated_m']
    if elapsed is not None:
        trajectory = (REPO / cfg['object']['trajectory']).resolve()
        if not trajectory.is_relative_to(REPO / 'data'):
            raise ValueError('Illustration trajectory must be a local data file')
        times, positions = recorded_positions(str(trajectory))
        t = elapsed % times[-1]
        position = [float(np.interp(t, times, positions[:, i])) for i in range(3)]
    moving = UsdGeom.Xformable(stage.GetPrimAtPath(root + '/Connector/Links/' + recipe['moving_link']))
    moving.ClearXformOpOrder();moving.AddTranslateOp().Set(Gf.Vec3d(*position))
    pose = np.eye(4); pose[:3,3] = position
    update_cable(stage, cfg, pose)
    far = UsdGeom.Xformable(stage.GetPrimAtPath(root + '/Connector/Links/' + recipe['far_link']))
    far.ClearXformOpOrder();far.AddTranslateOp().Set(Gf.Vec3d(*cfg['object']['far_position_m']))


def update_cable(stage, cfg, connector_transform=None, timecode=None):
    """Visual tube follows the observed connector; never writes a rigid pose."""
    from pxr import Gf, Usd, UsdGeom
    from object_builder.geometry import tube
    from object_builder.geometry_tools import sample_route
    root = cfg['object']['prim']
    recipe = json.loads((Path(cfg['task']) / 'metadata/assembly.json').read_text())
    if connector_transform is None:
        from envs.common.scene import matrix
        connector_transform = np.linalg.inv(matrix(stage, root+'/Connector')) @ matrix(
            stage, root+'/Connector/Links/'+recipe['moving_link'])
    timecode = Usd.TimeCode.Default() if timecode is None else Usd.TimeCode(timecode)
    controls = np.array(cfg['object']['cable_controls_m'], dtype=float)
    anchor = (connector_transform @ np.r_[recipe['anchor_point_m'], 1])[:3]
    controls[1] += anchor - controls[0];controls[0] = anchor
    points, faces = tube(sample_route(controls.tolist(), 20), recipe['cable_radius_m'], 20)
    mesh = UsdGeom.Mesh.Get(stage, root + '/Connector/' + recipe['cable_path'])
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in points], timecode)
    # The cable remains visual only; update its extent after a layout override.
    mesh.GetExtentAttr().Set([Gf.Vec3f(*np.min(points, axis=0)), Gf.Vec3f(*np.max(points, axis=0))], timecode)
