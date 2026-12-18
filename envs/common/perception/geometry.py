"""Shared finite-box convex-hull collision geometry.

A generic convex visual component (built from arbitrary mesh vertices) tested
against an axis-aligned box of a given size -- the primitive close_laptop's
contact reconstruction uses for its lid/finger geometry, with no lid-specific
numbers baked in here. A task wraps this with its own fixed box bounds (see
envs.close_laptop.contact.Surface) to get back its original, task-specific
call signatures unchanged.
"""
import numpy as np
from scipy.spatial import ConvexHull


class ConvexSurface:
    def __init__(self, vertices, link=0, path=''):
        self.vertices = np.asarray(vertices, dtype=float)
        hull = ConvexHull(self.vertices, qhull_options="QJ")
        self.faces = hull.simplices
        self.edges = np.unique(np.sort(np.concatenate([
            self.faces[:, [0, 1]], self.faces[:, [1, 2]],
            self.faces[:, [2, 0]]]), axis=1), axis=0)
        self.link, self.path = link, path

    def support(self, v, lower, upper):
        """Lowest surface point clipped to a finite rectangular footprint.

        ``lower``/``upper`` are the box's 3-vector bounds (only their xy
        components bound the footprint; ``upper[2]`` is the reference
        top-face height the returned gap is measured against). Vertices
        alone miss triangles crossing the footprint's outer edge. Include
        edge/rectangle intersections and triangle/rectangle-corner crossings.
        """
        lo, hi = lower[:2], upper[:2]
        if np.any(v[:, :2].max(0) < lo) or np.any(v[:, :2].min(0) > hi):
            return np.inf, None
        candidates = [v]
        e = v[self.edges]; a = e[:, 0]; d = e[:, 1]-a
        for axis, b in [(0, lo[0]), (0, hi[0]), (1, lo[1]), (1, hi[1])]:
            den = d[:, axis]
            t = np.divide(b-a[:, axis], den, out=np.full(len(a), -1.), where=abs(den)>1e-12)
            ok = (t>=0)&(t<=1)
            candidates.append(a[ok]+t[ok, None]*d[ok])
        tri = v[self.faces]; a = tri[:, 0]; u = tri[:, 1]-a; w = tri[:, 2]-a
        det = u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0]
        for x in (lo[0], hi[0]):
            for y in (lo[1], hi[1]):
                dx, dy = x-a[:, 0], y-a[:, 1]
                s = np.divide(dx*w[:, 1]-dy*w[:, 0], det, out=np.full(len(a), -1.), where=abs(det)>1e-12)
                t = np.divide(u[:, 0]*dy-u[:, 1]*dx, det, out=np.full(len(a), -1.), where=abs(det)>1e-12)
                ok = (s>=0)&(t>=0)&(s+t<=1)
                candidates.append(a[ok]+s[ok, None]*u[ok]+t[ok, None]*w[ok])
        p = np.concatenate(candidates)
        p = p[np.all((p[:, :2]>=lo-1e-9)&(p[:, :2]<=hi+1e-9), axis=1)]
        if not len(p):
            return np.inf, None
        p = p[np.argmin(p[:, 2])]
        return p[2]-upper[2], p

    def overlap(self, v, lower, upper, exterior_axis=None):
        """Signed convex/box overlap using all separating axes (metres).

        Positive means penetration; negative means a separating axis exists.
        The convex visual component is conservative for concave mesh cavities.
        """
        tri = v[self.faces]
        normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        directions = v[self.edges[:, 1]]-v[self.edges[:, 0]]
        axes = np.concatenate([np.eye(3), normals,
            np.cross(directions[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)])
        norm = np.linalg.norm(axes, axis=1); axes = axes[norm>1e-10]/norm[norm>1e-10, None]
        _, unique = np.unique(np.round(axes, 7), axis=0, return_index=True)
        axes = axes[unique]
        center, half = (lower+upper)/2, (upper-lower)/2
        if exterior_axis is not None:
            # Exclude the back of a thin panel while retaining its finite rim.
            # Both axis orientations are needed before selecting the halfspace.
            axes = np.concatenate([axes, -axes])
            axes = axes[axes[:, exterior_axis] >= -1e-9]
            return float(-((v@axes.T).min(0)-(axes@center+abs(axes)@half)).max())
        proj = v@axes.T; mid = axes@center; radius = abs(axes)@half
        return float(np.minimum(proj.max(0)-(mid-radius), mid+radius-proj.min(0)).min())
