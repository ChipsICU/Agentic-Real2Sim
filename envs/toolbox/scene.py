"""Toolbox placement and drawer state in the shared workcell."""
import math
from envs.common.object_scene import build, validate


def apply_state(stage, cfg, elapsed=None):
    from pxr import Gf
    obj = cfg['object']
    q = obj.get('drawer_coordinate_m', 0.)
    if elapsed is not None:
        q = -.04 * (1 - math.cos(2 * math.pi * elapsed / 10))
    stage.GetPrimAtPath(obj['prim'] + '/Links/drawer').GetAttribute('xformOp:translate').Set(Gf.Vec3d(0, q, 0))
