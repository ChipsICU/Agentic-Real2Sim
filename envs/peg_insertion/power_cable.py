"""Socket lead routed over the table edge; visual only, like the arm harness."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade
from robots.common.cable_frames import sample_route

SOCKET = '/World/Task/Socket'
PATH = '/World/Task/SocketPowerCable'
RADIUS = .0031


def route(stage):
    cache = UsdGeom.XformCache()
    socket = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(SOCKET)))
    # Start inside the original strain relief, following its local +X exit.
    lead = np.array([[.103, .010, -.017], [.14, .010, -.018], [.19, .022, -.028]])
    lead = (np.c_[lead, np.ones(len(lead))] @ socket)[:, :3]
    exit_x = socket[0, 0]
    holder_x = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Task/Holder'))[3][0]
    sign = (1 if exit_x > 0 else -1) if abs(exit_x) > .5 else (1 if holder_x < 0 else -1)
    # Side lane keeps the free lead clear of both holder positions and outlets.
    controls = np.vstack([lead, [sign*.34, .14, .774], [sign*.44, .22, .774],
                          [sign*.53, .24, .74], [sign*.56, .25, .55],
                          [sign*.57, .25, .20], [sign*.62, .28, .009],
                          [sign*.82, .42, .004], [sign*.93, .62, .004],
                          [sign*.79, .72, .004], [sign*.65, .56, .004]])
    points, _ = sample_route(controls, subdivisions=20)
    # The tabletop and floor support the cable; prevent spline overshoot.
    tabletop = (np.abs(points[:, 0]) < .497) & (np.abs(points[:, 1]) < .297)
    points[tabletop, 2] = np.maximum(points[tabletop, 2], .770 + RADIUS)
    points[:, 2] = np.maximum(points[:, 2], RADIUS + .001)
    return points


def update(stage):
    """Follow the socket at reset, while the far end stays on the floor."""
    if not stage.GetPrimAtPath(PATH):
        return
    points = route(stage)
    curve = UsdGeom.BasisCurves.Get(stage, PATH)
    curve.GetCurveVertexCountsAttr().Set([len(points)])
    curve.GetPointsAttr().Set([Gf.Vec3f(*p) for p in points])
    curve.CreateExtentAttr().Set([Gf.Vec3f(*(points.min(0)-RADIUS)),
                                 Gf.Vec3f(*(points.max(0)+RADIUS))])
    curve.GetPrim().CreateAttribute('cable:length_m', Sdf.ValueTypeNames.Double).Set(
        float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))


def create(stage):
    # Keep source assets and their collision geometry unchanged.
    UsdGeom.Imageable(stage.GetPrimAtPath(SOCKET + '/Cable')).MakeInvisible()
    curve = UsdGeom.BasisCurves.Define(stage, PATH)
    curve.CreateTypeAttr('linear')
    curve.CreateWidthsAttr([2*RADIUS])
    curve.SetWidthsInterpolation('constant')
    UsdShade.MaterialBindingAPI.Apply(curve.GetPrim()).Bind(
        UsdShade.Material.Get(stage, '/World/Task/Looks/Socket_Cable'))
    curve.GetPrim().CreateRelationship('attachment:socket').SetTargets([SOCKET])
    update(stage)
