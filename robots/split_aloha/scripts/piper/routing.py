"""Shared cable/tie anchors and geometric clearance from the visual triangles.

This is a deterministic kinematic routing constraint, not a cable physics solver.
Isaac's Warp BVHs retain concave mesh detail and accelerate distance queries.
"""

import mujoco as mj
import numpy as np
import warp as wp
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def link_section(model, body, x):
    """Intersect the actual visual triangles with a transverse tie plane."""
    section = []
    for gid in range(model.ngeom):
        if model.geom_group[gid] != 2 or model.geom_bodyid[gid] != model.body(body).id:
            continue
        mid = model.geom_dataid[gid]
        vertices = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
        vertices = Rotation.from_quat(np.roll(model.geom_quat[gid], -1)).apply(vertices)+model.geom_pos[gid]
        faces = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid]+model.mesh_facenum[mid]]
        triangles = vertices[faces]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = triangles[:, i], triangles[:, j]
            crossing = ((a[:, 0]-x)*(b[:, 0]-x) <= 0) & (np.abs(b[:, 0]-a[:, 0]) > 1e-10)
            a, b = a[crossing], b[crossing]
            if len(a):
                t = (x-a[:, 0])/(b[:, 0]-a[:, 0])
                section.append((a+(b-a)*t[:, None])[:, 1:])
    points = np.concatenate(section)
    return points[ConvexHull(points).vertices]


def tie_layout(model, config):
    """The cable centre and the strap envelope use the same link-local data."""
    radius = config["cables"]["main_radius_m"]
    result = []
    for raw in config["cable_ties"]:
        tie = dict(raw)
        x, y = tie["x_m"], tie["cable_y_m"]
        section = link_section(model, tie["body"], x)
        crossings = []
        for a, b in zip(section, np.roll(section, -1, axis=0)):
            if (a[0]-y)*(b[0]-y) <= 0 and abs(b[0]-a[0]) > 1e-10:
                crossings.append(float(a[1]+(b[1]-a[1])*(y-a[0])/(b[0]-a[0])))
        if not crossings:
            raise ValueError(f"Tie {tie['name']} lies outside its link cross-section")
        # Front face of the arm is local -Z, and the lead runs below the label.
        tie["anchor"] = np.array([x, y, min(crossings)-radius-0.0018])
        theta = np.linspace(0, 2*np.pi, 64, endpoint=False)
        cable = tie["anchor"][1:] + radius*np.column_stack([np.cos(theta), np.sin(theta)])
        envelope = np.concatenate([section, cable,
                                   link_section(model, tie["body"], x-0.0016),
                                   link_section(model, tie["body"], x+0.0016)])
        # Offset the convex wrapping contour by the nylon thickness/fit gap.
        directions = np.column_stack([np.cos(theta), np.sin(theta)])
        envelope = (envelope[:, None, :]+0.00065*directions[None, :, :]).reshape(-1, 2)
        tie["perimeter"] = envelope[ConvexHull(envelope).vertices]
        result.append(tie)
    return result


def sample_route(controls, pinned=(), subdivisions=24):
    """Centripetal C1 curve with exact knots, including each cable-tie centre."""
    controls = np.asarray(controls)
    intervals = np.sqrt(np.maximum(np.linalg.norm(np.diff(controls, axis=0), axis=1), 1e-8))
    knots = np.r_[0, np.cumsum(intervals)]
    secants = np.diff(controls, axis=0)/intervals[:, None]
    tangents = np.empty_like(controls)
    tangents[0], tangents[-1] = secants[0], secants[-1]
    tangents[1:-1] = ((secants[:-1]*intervals[1:, None] + secants[1:]*intervals[:-1, None])
                      /(intervals[:-1]+intervals[1:])[:, None])
    t = np.r_[np.concatenate([np.linspace(a, b, subdivisions, endpoint=False)
                               for a, b in zip(knots[:-1], knots[1:])]), knots[-1]]
    points = CubicHermiteSpline(knots, controls, tangents, axis=0)(t)
    return points, np.array([i*subdivisions for i in pinned], dtype=int)


@wp.kernel
def _mesh_distances(points: wp.array(dtype=wp.vec3),
                    positions: wp.array(dtype=wp.vec3),
                    rotations: wp.array(dtype=wp.mat33),
                    meshes: wp.array(dtype=wp.uint64),
                    distances: wp.array2d(dtype=wp.float32),
                    normals: wp.array2d(dtype=wp.vec3)):
    i, j = wp.tid()
    rotation = rotations[j]
    local = wp.transpose(rotation) @ (points[i]-positions[j])
    result = wp.mesh_query_point_sign_winding_number(meshes[j], local, 2.0)
    if result.result:
        closest = wp.mesh_eval_position(meshes[j], result.face, result.u, result.v)
        delta = local-closest
        distance = wp.length(delta)*result.sign
        distances[i, j] = distance
        if wp.abs(distance) > 1e-9:
            normals[i, j] = rotation @ (delta/distance)
    else:
        distances[i, j] = 2.0


class MeshClearance:
    gap = 0.0012

    def __init__(self, xml, attachments=()):
        self.model = mj.MjModel.from_xml_path(str(xml))
        self.data = mj.MjData(self.model)
        self.device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.bodies = np.arange(1, self.model.nbody)
        self.meshes = []
        for body in self.bodies:
            verts, faces = [], []
            count = 0
            for gid in range(self.model.ngeom):
                if self.model.geom_group[gid] != 2 or self.model.geom_bodyid[gid] != body:
                    continue
                mid = self.model.geom_dataid[gid]
                v = self.model.mesh_vert[self.model.mesh_vertadr[mid]:self.model.mesh_vertadr[mid]+self.model.mesh_vertnum[mid]]
                v = Rotation.from_quat(np.roll(self.model.geom_quat[gid], -1)).apply(v)+self.model.geom_pos[gid]
                f = self.model.mesh_face[self.model.mesh_faceadr[mid]:self.model.mesh_faceadr[mid]+self.model.mesh_facenum[mid]]
                verts.append(v)
                faces.append(f+count)
                count += len(v)
            v, remap = np.unique(np.round(np.concatenate(verts), 7), axis=0, return_inverse=True)
            f = remap[np.concatenate(faces)]
            self.meshes.append(wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=self.device),
                                       indices=wp.array(f.ravel(), dtype=wp.int32, device=self.device),
                                       support_winding_number=True))
        for body, path in attachments:
            mesh = np.load(path)
            v, remap = np.unique(np.round(mesh["vertices"], 7), axis=0, return_inverse=True)
            f = remap[mesh["faces"]]
            self.meshes.append(wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=self.device),
                                       indices=wp.array(f.ravel(), dtype=wp.int32, device=self.device),
                                       support_winding_number=True))
            self.bodies = np.r_[self.bodies, self.model.body(body).id]
        self.mesh_ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=self.device)

    def pose(self, qpos):
        self.data.qpos[:] = qpos
        mj.mj_kinematics(self.model, self.data)
        self.positions = wp.array(self.data.xpos[self.bodies], dtype=wp.vec3, device=self.device)
        self.rotations = wp.array(self.data.xmat[self.bodies].reshape(-1, 3, 3), dtype=wp.mat33, device=self.device)

    def query(self, points):
        n, b = len(points), len(self.bodies)
        distances = wp.zeros((n, b), dtype=wp.float32, device=self.device)
        normals = wp.zeros((n, b), dtype=wp.vec3, device=self.device)
        wp.launch(_mesh_distances, dim=(n, b),
                  inputs=[wp.array(points, dtype=wp.vec3, device=self.device),
                          self.positions, self.rotations, self.mesh_ids],
                  outputs=[distances, normals], device=self.device)
        distances, normals = distances.numpy(), normals.numpy()
        index = np.argmin(distances, axis=1)
        return distances[np.arange(n), index], normals[np.arange(n), index]

    def minimum_gaps(self, points, radius):
        distances, _ = self.query(points)
        return distances-radius

    def project(self, points, radius, pinned=()):
        """Push the cable skin outside visual triangles, retaining attachment knots."""
        points = np.asarray(points).copy()
        fixed = np.zeros(len(points), dtype=bool)
        fixed[pinned] = True
        target = radius+self.gap
        for iteration in range(10):
            before = points.copy()
            distance, normal = self.query(points)
            correction = np.maximum(target-distance+1e-5, 0)
            correction[fixed] = 0
            points += normal*correction[:, None]
            maximum = float(correction.max())
            if maximum < 2e-5:
                break
            # Spread a correction over neighbouring cable samples to avoid kinks.
            if iteration < 6:
                displacement = points-before
                smooth = displacement.copy()
                smooth[1:-1] = 0.25*displacement[:-2]+0.5*displacement[1:-1]+0.25*displacement[2:]
                smooth[fixed] = 0
                points = before+smooth
        return points
