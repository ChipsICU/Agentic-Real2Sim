"""Finite-surface contact reconstruction; never changes the source recording.

The lid is a passive hinge. Its measured-image prior is replaced by the
nonpenetrating envelope of the visible finger geometry. Small, explicitly
exported joint corrections resolve registration error at contact onset and at
the closed stop. This is a geometric reconstruction, not a force simulation.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq, minimize
from envs.common.physics import smoothstep
from envs.common.perception.geometry import ConvexSurface


LOWER = np.array([-.164, -.225, .0001])
UPPER = np.array([.164, 0., .0047])


class Surface(ConvexSurface):
    """ConvexSurface fixed to this task's finite lid footprint and box."""

    def support(self, v):
        return super().support(v, LOWER, UPPER)

    def overlap(self, v, lower=LOWER, upper=UPPER):
        return super().overlap(v, lower, upper)


def extract(stage, paths):
    from pxr import Usd, UsdGeom
    from envs.common.scene import matrix
    result = []
    for j, path in enumerate(paths):
        inverse = np.linalg.inv(matrix(stage, path))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            name = str(prim.GetPath())
            owners = [p for p in paths if name.startswith(p+'/')]
            if max(owners, key=len) != path or '/Collision_' in name:
                continue
            geom = UsdGeom.Imageable(prim)
            if geom.ComputeVisibility() == 'invisible' or geom.ComputePurpose() == 'guide':
                continue
            v = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            transform = inverse@matrix(stage, name)
            v = v@transform[:3, :3].T+transform[:3, 3]
            if len(v)<4:
                continue
            hull = ConvexHull(v, qhull_options="QJ")
            result.append(Surface(v[hull.vertices], j, name))
    return result


def lid_frame(cfg, angle):
    yaw = Rotation.from_euler('z', cfg['layout']['laptop_yaw_deg'], degrees=True).as_matrix()
    origin = np.asarray(cfg['layout']['laptop_translation_m'])+yaw@np.array([0, .1125, .0103])
    rotation = yaw@Rotation.from_euler('x', -angle, degrees=True).as_matrix()
    return rotation, origin


def support(components, poses, cfg, angle, inset=0.):
    rotation, origin = lid_frame(cfg, angle)
    best = (np.inf, None)
    for c in components:
        pose = poses[c.link]
        v = (c.vertices@pose[:3, :3].T+pose[:3, 3]-origin)@rotation
        if inset:
            lower=LOWER.copy();upper=UPPER.copy()
            lower[:2]+=inset;upper[:2]-=inset
            gap,point=ConvexSurface.support(c,v,lower,upper)
        else:
            gap, point = c.support(v)
        if gap < best[0]:
            best = gap, point
    return best


def separation(components, poses, cfg, angle, exterior=False):
    """Continuous signed SAT clearance, including contact at the lid edge."""
    rotation, origin = lid_frame(cfg, angle)
    overlaps = []
    for c in components:
        pose = poses[c.link]
        v = (c.vertices@pose[:3, :3].T+pose[:3, 3]-origin)@rotation
        overlaps.append(ConvexSurface.overlap(c, v, LOWER, UPPER, exterior_axis=2 if exterior else None))
    return -max(overlaps)


def contact_point(components, poses, cfg, angle):
    """Closest point on the bounded lid, via a convex distance minimization."""
    rotation, origin = lid_frame(cfg, angle)
    best = (np.inf, None)
    for c in components:
        pose = poses[c.link]
        v = (c.vertices@pose[:3, :3].T+pose[:3, 3]-origin)@rotation
        hull = ConvexHull(v, qhull_options='QJ')
        a, b = hull.equations[:, :3], hull.equations[:, 3]
        def objective(x):
            delta = x-np.clip(x, LOWER, UPPER)
            return delta@delta
        solved = minimize(objective, v.mean(0), jac=lambda x:2*(x-np.clip(x, LOWER, UPPER)),
            method='SLSQP', constraints=[dict(type='ineq', fun=lambda x:-a@x-b, jac=lambda x:-a)],
            options=dict(ftol=1e-16, maxiter=100))
        if solved.success and solved.fun<best[0]:
            best = solved.fun, np.clip(solved.x, LOWER, UPPER)
    if best[1] is None:
        raise RuntimeError('Could not calculate convex contact witness')
    return best[1]


def reconstruct(qpos, poses, components, cfg, observed_angles=None):
    """Return derived joints, hinge angles, and auditable contact diagnostics."""
    if observed_angles is not None:
        return reconstruct_observed(qpos, poses, components, cfg, observed_angles)
    # Excluding inward-facing normals prevents a nearest-distance optimizer
    # from jumping from the rim to the screen side of this thin panel.
    from functools import partial
    surface_gap = partial(separation, exterior=True)
    import mujoco as mj
    from robots.split_aloha.paths import PIPER_XML
    settings = cfg['contact_reconstruction']
    start, end = settings['contact_frames']
    clearance = settings['clearance_m']
    offset = 0 if cfg['episode']=='left' else 9
    active = [c for c in components if c.link in (offset+7, offset+8)]
    if observed_angles is not None:
        angles = np.asarray(observed_angles, dtype=float).copy()
        envelope = angles.copy()
        if angles.shape != (len(qpos),) or not np.isfinite(angles).all():
            raise ValueError("Observed angles must cover every recorded frame")
    else:
        # The passive-hinge envelope only decreases when the fingers demand it.
        angle = float(cfg['lid']['initial_deg']); envelope = []
        for frame in range(len(qpos)):
            def gap(a): return support(active, poses[frame], cfg, a)[0]-clearance
            if gap(angle)<0:
                angle = brentq(gap, 0, angle, xtol=1e-10) if gap(0)>0 else 0.
            envelope.append(angle)
        envelope = np.asarray(envelope)
        # Registration errors at the top edge must not teleport the passive lid.
        # Blend its onset, then use bounded IK to keep the visible fingers touching.
        t = np.clip((np.arange(len(qpos))-start)/settings['onset_blend_frames'], 0, 1)
        blend = smoothstep(t)
        angles = cfg['lid']['initial_deg']*(1-blend)+envelope*blend
        a = settings['closing_blend_start']
        t = np.clip((np.arange(len(qpos))-a)/(end-a), 0, 1)
        angles *= 1-smoothstep(t)
        # Monotone smoothing removes sample noise without advancing first contact.
        for i in range(start+1, end):
            angles[i] = .65*angles[i]+.35*angles[i-1]
        angles[end:] = 0.
        angles = np.minimum.accumulate(angles)
    model = mj.MjModel.from_xml_path(str(PIPER_XML)); data = mj.MjData(model)
    base = poses[0, offset].copy()
    ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'base_link' if i==0 else f'link{i}') for i in range(9)]
    begin = 0 if offset==0 else 7
    result = qpos.copy(); last_delta = np.zeros(6); gaps = []; points = []
    def arm_poses(q, frame):
        data.qpos[:] = np.r_[q, qpos[frame, begin+6]/2, -qpos[frame, begin+6]/2]
        mj.mj_forward(model, data)
        p = np.tile(np.eye(4), (9, 1, 1))
        p[:, :3, :3] = data.xmat[ids].reshape(-1, 3, 3)
        p[:, :3, 3] = data.xpos[ids]
        current = poses[frame].copy(); current[offset:offset+9] = base@p
        return current
    for frame in range(len(qpos)):
        ref = qpos[frame, begin:begin+6]
        raw_gap = surface_gap(active, poses[frame], cfg, angles[frame])
        # Before/after contact retain exact recorded joints when they are clear.
        contact = start<=frame<=end
        q = ref.copy()
        if contact or raw_gap<clearance:
            def constraint(q):
                return surface_gap(active, arm_poses(q, frame), cfg, angles[frame])-clearance
            def objective(q):
                delta = q-ref
                return np.dot(delta, delta)+2.*np.dot(delta-last_delta, delta-last_delta)
            bound = settings['max_joint_correction_rad']
            bounds = [(max(r-bound, model.jnt_range[i, 0]), min(r+bound, model.jnt_range[i, 1])) for i, r in enumerate(ref)]
            solved = minimize(objective, ref+last_delta, method='SLSQP', bounds=bounds,
                constraints=[dict(type='eq' if contact else 'ineq', fun=constraint)],
                options=dict(ftol=1e-10, maxiter=100, eps=1e-6))
            residual = constraint(solved.x)
            if (abs(residual) if contact else max(-residual, 0.))>2e-5:
                raise RuntimeError(f'{cfg["episode"]} contact IK failed at {frame}: {solved.message}; gap={constraint(solved.x)}')
            q = solved.x
        result[frame, begin:begin+6] = q
        last_delta = q-ref
        current = arm_poses(q, frame)
        g = surface_gap(active, current, cfg, angles[frame])
        point = contact_point(active, current, cfg, angles[frame]) if contact else None
        gaps.append(g); points.append(point if point is not None else [np.nan]*3)
    # Carry the contact correction smoothly into the approach and withdrawal.
    # These samples remain separate from, and aligned with, the original data.
    ramp = settings.get('joint_blend_frames', 10)
    for boundary, direction in ((start, -1), (end, 1)):
        delta = result[boundary, begin:begin+6]-qpos[boundary, begin:begin+6]
        for step in range(1, ramp):
            frame = boundary+direction*step
            if not 0<=frame<len(qpos):
                continue
            t = step/ramp; weight = 1-smoothstep(t)
            result[frame, begin:begin+6] = qpos[frame, begin:begin+6]+weight*delta
            gaps[frame] = surface_gap(active, arm_poses(result[frame, begin:begin+6], frame), cfg, angles[frame])
    margins = np.full(len(qpos), clearance)
    # These are servo targets, not kinematically authored robot states. Retain
    # the swept target overlap for diagnosis; PhysX resolves actual contact.
    # A discontinuous target must not be reported as a collision-free animation.
    current = np.array([arm_poses(q[begin:begin+6], f) for f, q in enumerate(result)])
    swept_penetration = []
    for frame in range(start, end):
        for alpha in (.25, .5, .75):
            interp = current[frame]*(1-alpha)+current[frame+1]*alpha
            gap = separation(active, interp, cfg, angles[frame]*(1-alpha)+angles[frame+1]*alpha)
            swept_penetration.append(max(-gap, 0.))
    return result, angles, dict(raw_contact_envelope_deg=envelope,
        contact_gap_m=np.asarray(gaps), contact_point_lid_m=np.asarray(points),
        contact_clearance_m=margins, target_swept_penetration_m=np.asarray(swept_penetration),
        joint_correction_rad=result-qpos)


def reconstruct_observed(qpos, poses, components, cfg, observed_angles):
    """Fit contact with the finite exterior, including fingers around its rim."""
    import mujoco as mj
    from robots.split_aloha.paths import PIPER_XML
    angles=np.asarray(observed_angles,dtype=float).copy()
    if angles.shape!=(len(qpos),) or not np.isfinite(angles).all():
        raise ValueError('Observed angles must cover every recorded frame')
    start,end=cfg['contact_frames']; settings=cfg['contact_reconstruction']
    offset=0 if cfg['episode']=='left' else 9; begin=0 if offset==0 else 7
    active=[c for c in components if c.link in (offset+7,offset+8)]
    model=mj.MjModel.from_xml_path(str(PIPER_XML));data=mj.MjData(model)
    ids=[model.body('base_link' if i==0 else f'link{i}').id for i in range(9)]
    base=poses[0,offset]; result=qpos.copy();last_delta=np.zeros(6)
    points=np.full((len(qpos),3),np.nan);gaps=np.full(len(qpos),np.nan)
    clearance=settings['clearance_m']
    preload=settings.get('servo_preload_m', 0.)
    inset=float(settings.get('contact_inset_m',0.))
    if not 0<=inset<.05:
        raise ValueError('Contact inset must be between zero and 50 mm')
    def arm_poses(q,frame):
        data.qpos[:]=np.r_[q,qpos[frame,begin+6]/2,-qpos[frame,begin+6]/2]
        mj.mj_forward(model,data)
        current=poses[frame].copy(); local=np.tile(np.eye(4),(9,1,1))
        local[:,:3,:3]=data.xmat[ids].reshape(9,3,3);local[:,:3,3]=data.xpos[ids]
        current[offset:offset+9]=base@local
        return current
    for frame in range(len(qpos)):
        reference=qpos[frame,begin:begin+6]; contact=start<=frame<=end
        def footprint_margin(q):
            current=arm_poses(q,frame)
            rotation,origin=lid_frame(cfg,angles[frame])
            vertices=np.concatenate([(c.vertices@current[c.link,:3,:3].T+
                current[c.link,:3,3]-origin)@rotation for c in active])
            return np.r_[vertices[:,:2].max(0)-(LOWER[:2]+inset),
                         (UPPER[:2]-inset)-vertices[:,:2].min(0)]-.0001
        def distance(q):
            current=arm_poses(q,frame)
            if contact:
                gap,_=support(active,current,cfg,angles[frame],inset)
                if np.isfinite(gap):return gap-(clearance-preload)
            return separation(active,current,cfg,angles[frame])-clearance
        if not contact and distance(reference)>=0:
            last_delta=np.zeros(6);continue
        bound=settings['max_joint_correction_rad']
        low=np.maximum(reference-bound,model.jnt_range[:6,0]);high=np.minimum(reference+bound,model.jnt_range[:6,1])
        def objective(q):
            delta=q-reference
            return delta@delta+2.*np.sum((delta-last_delta)**2)
        constraints=[dict(type='eq' if contact else 'ineq',fun=distance)]
        if contact and inset:
            constraints.append(dict(type='ineq',fun=footprint_margin))
        solved=minimize(objective,np.clip(reference+last_delta,low,high),method='SLSQP',bounds=list(zip(low,high)),
            constraints=constraints,
            options=dict(ftol=1e-10,maxiter=180,eps=1e-6))
        error=distance(solved.x)
        if (abs(error) if contact else max(-error,0.))>1e-4:
            raise RuntimeError(f'{cfg["episode"]} finite exterior contact failed at {frame}: {solved.message}; gap={error}')
        current=arm_poses(solved.x,frame)
        if contact:
            gap,point=support(active,current,cfg,angles[frame],inset)
            if point is None or abs(gap-(clearance-preload))>1e-4:
                raise RuntimeError(f'No finite exterior contact witness at {frame}')
            gaps[frame]=gap;points[frame]=point
        result[frame,begin:begin+6]=solved.x;last_delta=solved.x-reference
    ramp=int(settings.get('joint_blend_frames',0))
    for boundary,direction in ((start,-1),(end,1)):
        delta=result[boundary,begin:begin+6]-qpos[boundary,begin:begin+6]
        for step in range(1,ramp):
            frame=boundary+direction*step
            if 0<=frame<len(qpos):
                result[frame,begin:begin+6]=qpos[frame,begin:begin+6]+(1-smoothstep(step/ramp))*delta
    return result,angles,dict(contact_gap_m=gaps,contact_point_lid_m=points,
        contact_frames=np.array([start,end]),contact_side=np.array('finite_exterior'),
        joint_correction_rad=result-qpos)


def save_geometry(output, components):
    vertices = []; meta = []
    for c in components:
        start = len(vertices); vertices.extend(c.vertices)
        meta.append(dict(path=c.path, link=c.link, start=start, end=len(vertices)))
    np.savez_compressed(Path(output)/'contact_geometry.npz', vertices=vertices)
    (Path(output)/'contact_geometry.json').write_text(json.dumps(meta, indent=2)+'\n')


def load_geometry(output):
    vertices = np.load(Path(output)/'contact_geometry.npz')['vertices']
    return [Surface(vertices[m['start']:m['end']], m['link'], m['path'])
            for m in json.loads((Path(output)/'contact_geometry.json').read_text())]


def audit(components, poses, angles, cfg, substeps=4):
    """Audit every visual convex component against lid and base, also between frames."""
    links = np.array([c.link for c in components])
    centers = np.array([(c.vertices.min(0)+c.vertices.max(0))/2 for c in components])
    halves = np.array([(c.vertices.max(0)-c.vertices.min(0))/2 for c in components])
    offset = 0 if cfg['episode']=='left' else 9
    active = [c for c in components if c.link in (offset+7, offset+8)]
    contacts = [separation(active, p, cfg, a) for p, a in zip(poses, angles)]
    collisions = []; worst = 0.
    base_rotation, origin = lid_frame(cfg, 0.)
    boxes = [('lid', LOWER, UPPER),
             ('base', np.array([-.164, -.225, -.0103]), np.array([.164, 0., -.0001]))]
    for sample in range((len(poses)-1)*substeps+1):
        t = sample/substeps; frame = min(int(t), len(poses)-2); alpha = t-frame
        p = poses[frame]*(1-alpha)+poses[frame+1]*alpha
        angle = angles[frame]*(1-alpha)+angles[frame+1]*alpha
        for name, lower, upper in boxes:
            rotation = lid_frame(cfg, angle)[0] if name=='lid' else base_rotation
            r = rotation.T@p[links, :3, :3]
            position = (p[links, :3, 3]-origin)@rotation
            center = np.einsum('nij,nj->ni', r, centers)+position
            half = np.einsum('nij,nj->ni', abs(r), halves)
            candidates = np.flatnonzero(np.all(center+half>lower, axis=1)&np.all(center-half<upper, axis=1))
            for j in candidates:
                c = components[j]; v = c.vertices@r[j].T+position[j]
                penetration = c.overlap(v, lower, upper)
                worst = max(worst, penetration)
                if penetration > .0005:
                    collisions.append(dict(frame=t, object=name, mesh=c.path, penetration_m=penetration))
    start, end = cfg['contact_reconstruction']['contact_frames']
    max_gap = float(max(contacts[start:end+1]))
    return dict(status='PASS' if not collisions and max_gap<=.001 else 'FAIL',
                max_penetration_m=worst, max_contact_gap_m=max_gap,
                gap_at_6s_m=float(contacts[180]), contact_frames=[start, end],
                sample_count=(len(poses)-1)*substeps+1, substeps_per_frame=substeps,
                tested_visual_components=len(components), penetration_tolerance_m=.0005,
                contact_tolerance_m=.001, collisions=collisions,
                scope='All visible link meshes including wrist accessories, conservative per-mesh convex hulls versus finite lid and base boxes. USD linear interframe transforms. No dynamics or force measurement.')
