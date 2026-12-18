"""Stable sleeve frames anchored at the cable's fixed base connector."""

import numpy as np
from math import sqrt
from scipy.interpolate import CubicHermiteSpline


def braid_points(main, radius):
    u = np.linspace(0, len(main) - 1, 400)
    fine = np.column_stack(
        [np.interp(u, np.arange(len(main)), main[:, i]) for i in range(3)]
    )
    tangent = np.gradient(fine, axis=0)
    lengths = np.linalg.norm(tangent, axis=1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError("Degenerate cable tangent")
    tangent /= lengths
    normals = np.empty_like(tangent)
    reference = np.array([0.0, 0.0, 1.0])
    first = reference - tangent[0] * np.dot(reference, tangent[0])
    if np.linalg.norm(first) < 1e-6:
        reference = np.array([1.0, 0.0, 0.0])
        first = reference - tangent[0] * np.dot(reference, tangent[0])
    normals[0] = first / np.linalg.norm(first)
    # Minimum-rotation transport avoids the former per-point reference-axis
    # switch at abs(tangent.z) == .92, which made moving braids jump in phase.
    # Scalar recurrence avoids allocating several tiny NumPy arrays per knot.
    # This is the same parallel transport, used at every recorded frame.
    rows = tangent.tolist()
    nx, ny, nz = normals[0]
    px, py, pz = rows[0]
    for i, (x, y, z) in enumerate(rows[1:], 1):
        ax, ay, az = py * z - pz * y, pz * x - px * z, px * y - py * x
        cosine = max(-1.0, min(1.0, px * x + py * y + pz * z))
        if cosine > -1.0 + 1e-8:
            cx, cy, cz = ay * nz - az * ny, az * nx - ax * nz, ax * ny - ay * nx
            d = 1.0 + cosine
            nx, ny, nz = (
                nx + cx + (ay * cz - az * cy) / d,
                ny + cy + (az * cx - ax * cz) / d,
                nz + cz + (ax * cy - ay * cx) / d,
            )
        projection = nx * x + ny * y + nz * z
        nx, ny, nz = nx - x * projection, ny - y * projection, nz - z * projection
        length = sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / length, ny / length, nz / length
        normals[i] = nx, ny, nz
        px, py, pz = x, y, z
    binormals = np.cross(tangent, normals)
    phase = np.linspace(0, 2 * np.pi * 75, len(fine))
    return {
        f"Braid{i}": fine
        + radius
        * (np.cos(theta)[:, None] * normals + np.sin(theta)[:, None] * binormals)
        for i in range(4)
        for theta in [(phase if i % 2 else -phase) + i * np.pi / 2]
    }


def sample_route(controls, pinned=(), subdivisions=24):
    """Centripetal C1 curve with exact knots, including each cable-tie centre."""
    controls = np.asarray(controls)
    intervals = np.sqrt(
        np.maximum(np.linalg.norm(np.diff(controls, axis=0), axis=1), 1e-8)
    )
    knots = np.r_[0, np.cumsum(intervals)]
    secants = np.diff(controls, axis=0) / intervals[:, None]
    tangents = np.empty_like(controls)
    tangents[0], tangents[-1] = secants[0], secants[-1]
    tangents[1:-1] = (
        secants[:-1] * intervals[1:, None] + secants[1:] * intervals[:-1, None]
    ) / (intervals[:-1] + intervals[1:])[:, None]
    t = np.r_[
        np.concatenate(
            [
                np.linspace(a, b, subdivisions, endpoint=False)
                for a, b in zip(knots[:-1], knots[1:])
            ]
        ),
        knots[-1],
    ]
    points = CubicHermiteSpline(knots, controls, tangents, axis=0)(t)
    return points, np.array([i * subdivisions for i in pinned], dtype=int)

