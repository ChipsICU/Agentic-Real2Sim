"""Surveyed fire stations and the folding platform trolley near reception."""

import math

import numpy as np
from pxr import Sdf, UsdGeom, UsdLux, UsdShade

from .details import bind, box, finish
from .finishes import planar, texture


def cylinder(stage, path, center, radius, length, mat, axis='Z'):
    obj = UsdGeom.Cylinder.Define(stage, path)
    obj.CreateAxisAttr(axis)
    obj.CreateRadiusAttr(radius)
    obj.CreateHeightAttr(length)
    obj.AddTranslateOp().Set(center)
    bind(obj, mat)
    return obj


def tube(stage, path, points, diameter, mat):
    obj = UsdGeom.BasisCurves.Define(stage, path)
    obj.CreatePointsAttr(points)
    obj.CreateCurveVertexCountsAttr([len(points)])
    obj.CreateTypeAttr('linear')
    obj.CreateWidthsAttr([diameter])
    obj.SetWidthsInterpolation('constant')
    bind(obj, mat)


def face(stage, path, y, z, w, h, mat):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [(u * w, y, z + v * h) for u, v in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]]
    )
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex')
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    bind(mesh, mat)


def fixtures(stage, path):
    for p in list(stage.GetPrimAtPath(path).GetChildren()):
        if p.GetName().startswith(
            (
                'Fire_cabinet',
                'Fire_recess',
                'Sign_062',
                'INS_020___glazed_cabinet',
                'Cart_bed',
                'Cart_grip',
                'Cart_handle',
                'Caster',
            )
        ):
            p.SetActive(False)
    steel = finish(stage, path, 'SatinSteel', (0.46, 0.48, 0.5), 0.58, 0.29)
    black = finish(stage, path, 'Tyre', (0.015, 0.014, 0.013), 0.04, 0.64)
    red = finish(stage, path, 'SafetyRed', (0.30, 0.022, 0.016), 0.17, 0.29)
    enamel = finish(stage, path, 'Housing', (0.66, 0.67, 0.65), 0.03, 0.4)
    lining = finish(stage, path, 'FireBox', (0.115, 0.026, 0.015), 0.13, 0.48)
    # Approximate the soft light reflected into the recess through its cover.
    for material, bounce in [(lining, (0.039, 0.018, 0.014)), (red, (0.052, 0.012, 0.009))]:
        shader = UsdShade.Shader.Get(stage, str(material.GetPath()) + '/Surface')
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(bounce)
    brass = finish(stage, path, 'Coupling', (0.39, 0.23, 0.09), 0.58, 0.28)
    glass = UsdShade.Material.Get(stage, path + '/_materials/Low_iron_safety_glass')
    # Rectified labels from video1, frames 0 and 360.
    labels = {
        n: texture(stage, path, n, n + '.png', (1.0, 1.0, 1.0), 0.54)
        for n in ('hydrant', 'call119', 'instructions', 'extinguishers')
    }
    for number, center, yaw in [(20, (-2.164, -2.497, 0.0), 90.0), (41, (-2.724, 7.317, 0.0), 1.089)]:
        root = path + f'/Hydrant_{number}'
        frame = UsdGeom.Xform.Define(stage, root)
        frame.AddTranslateOp().Set(center)
        frame.AddRotateZOp().Set(yaw)
        fill = UsdLux.RectLight.Define(stage, root + '/Bounce')
        fill.AddTranslateOp().Set((0, -0.014, 0.91))
        fill.AddRotateXOp().Set(90.0)
        fill.CreateWidthAttr(0.5)
        fill.CreateHeightAttr(1.52)
        fill.CreateSpecularAttr(0.12)
        fill.CreateIntensityAttr(25.0 if number == 20 else 15.0)

        def block(name, xyz, dims, material, root=root):
            box(stage, root + '/' + name, xyz, dims, material)

        # Local -Y faces the observer. The front is flush with the white surround.
        depth = 0.65 if number == 20 else 0.25
        block('Back', (0, 0.17, 0.92), (0.635, 0.04, 1.61), lining)
        block('Plinth', (0, depth / 2 - 0.012, 0.058), (0.94, depth, 0.116), black)
        block('Lintel', (0, depth / 2, 2.305), (0.94, depth, 1.17), enamel)
        for i, s in enumerate([-1, 1]):
            block(f'Pier{i}', (0.389 * s, depth / 2, 0.916), (0.162, depth, 1.605), enamel)
            block(f'Stile{i}', (0.287 * s, 0.065, 0.917), (0.044, 0.18, 1.606), steel)
        for j, z in enumerate([0.141, 0.804, 1.693]):
            block(f'Rail{j}', (0, 0.065, z), (0.533, 0.18, 0.054), steel)
        for j, (z, h) in enumerate([(0.472, 0.61), (1.248, 0.834)]):
            face(stage, root + f'/Pane{j}', -0.018, z, 0.535, h, glass)
            for i, s in enumerate([-1, 1]):
                cylinder(
                    stage,
                    root + f'/Hinge{j}_{i}',
                    (-0.291, -0.026, z + s * h * 0.36),
                    0.009,
                    0.066,
                    steel,
                )
            block(f'Latch{j}', (0.286, -0.03, z), (0.02, 0.014, 0.075), black)
            cylinder(stage, root + f'/Lock{j}', (0.286, -0.046, z), 0.011, 0.023, steel, 'Y')
        for name, z, w, h in [
            ('hydrant', 1.508, 0.324, 0.133),
            ('call119', 1.22, 0.175, 0.085),
            ('instructions', 0.936, 0.468, 0.149),
            ('extinguishers', 0.574, 0.222, 0.074),
        ]:
            face(stage, root + '/' + name, -0.026, z, w, h, labels[name])

        cylinder(stage, root + '/Drum', (0.026, 0.113, 1.335), 0.222, 0.064, red, 'Y')
        for i in range(6):
            r = 0.06 + i * 0.027
            tube(
                stage,
                root + f'/Coil{i}',
                [
                    (0.026 + r * math.cos(t), 0.064, 1.335 + r * math.sin(t))
                    for t in np.linspace(0, math.tau, 64)
                ],
                0.025,
                red,
            )
        cylinder(stage, root + '/Spindle', (0.026, 0.05, 1.335), 0.04, 0.048, steel, 'Y')
        cylinder(stage, root + '/Nozzle', (-0.208, 0.057, 1.186), 0.024, 0.34, steel)
        cylinder(stage, root + '/Socket', (-0.208, 0.057, 1.326), 0.034, 0.068, brass)
        tube(
            stage,
            root + '/Hose',
            [
                (0.211, 0.046, 1.293),
                (0.22, 0.046, 1.095),
                (0.199, 0.046, 1.042),
                (0.138, 0.046, 1.015),
                (-0.208, 0.046, 1.015),
            ],
            0.028,
            red,
        )
        for i, x in enumerate([-0.135, 0.135]):
            p = root + f'/Bottle{i}'
            cylinder(stage, p, (x, 0.081, 0.394), 0.076, 0.44, red)
            cap = UsdGeom.Sphere.Define(stage, p + '/Shoulder')
            cap.CreateRadiusAttr(0.076)
            cap.AddTranslateOp().Set((0, 0, 0.22))
            cap.AddScaleOp().Set((1.0, 1.0, 0.68))
            bind(cap, red)
            cylinder(stage, p + '/Collar', (0, 0, 0.278), 0.025, 0.044, brass)
            block(f'Lever{i}', (x + 0.042, 0.069, 0.709), (0.136, 0.024, 0.018), black)
            block(f'Sticker{i}', (x, 0.003, 0.417), (0.048, 0.002, 0.05), enamel)
            tube(
                stage,
                root + f'/Pipe{i}',
                [
                    (x, 0.069, 0.696),
                    (x - 0.084, 0.069, 0.693),
                    (x - 0.102, 0.069, 0.646),
                    (x - 0.102, 0.069, 0.33),
                ],
                0.015,
                black,
            )
    trolley(stage, path, steel, black, red)


def trolley(stage, path, steel, black, red):
    root = path + '/Trolley'
    frame = UsdGeom.Xform.Define(stage, root)
    frame.AddTranslateOp().Set((5.442, 3.943, 0.0))
    deck = finish(stage, path, 'Galvanised', (0.36, 0.39, 0.4), 0.34, 0.48)
    tread = texture(stage, path, 'Tread', 'tread.png', (0.9, 0.91, 0.93), 0.46)
    rubber = finish(stage, path, 'Grip', (0.127, 0.012, 0.012), 0.08, 0.58)
    for j, (z, w, d, r, mat) in enumerate(
        [(0.145, 0.334, 0.561, 0.048, black), (0.163, 0.332, 0.559, 0.047, deck)]
    ):
        ring = [
            (sx * (w - r) + r * math.cos(t), sy * (d - r) + r * math.sin(t))
            for k, (sx, sy) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)])
            for t in np.linspace(k * math.pi / 2, (k + 1) * math.pi / 2, 9)
        ]
        n = len(ring)
        mesh = UsdGeom.Mesh.Define(stage, root + f'/Platform{j}')
        mesh.CreatePointsAttr([(x, y, z + h) for h in [-0.011, 0.011] for x, y in ring])
        faces = [list(reversed(range(n))), list(range(n, 2 * n))]
        faces.extend([[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)])
        mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        mesh.CreateFaceVertexCountsAttr(list(map(len, faces)))
        mesh.CreateSubdivisionSchemeAttr('none')
        if j:
            planar(mesh, [0, 1], (-0.665, -1.12), (0.5, 0.5), tread)
        else:
            bind(mesh, mat)
    for j, s in enumerate([-1, 1]):
        x = s * 0.258
        for i, y in enumerate([-0.426, 0.426]):
            p = root + f'/Caster{j}_{i}'
            cylinder(stage, p, (x, y, 0.056), 0.056, 0.043, black, 'X')
            cylinder(stage, p + '/Hub', (0, 0, 0), 0.033, 0.048, steel, 'X')
            cylinder(stage, p + '/Axle', (0, 0, 0), 0.01, 0.071, black, 'X')
            for k, side in enumerate([-1, 1]):
                box(stage, p + f'/Fork{k}', (0.028 * side, 0.009, 0.034), (0.006, 0.047, 0.087), steel)
            cylinder(stage, p + '/Swivel', (0, 0.012, 0.068), 0.036, 0.025, steel)
        box(stage, root + f'/Bracket{j}', (x, -0.473, 0.2), (0.052, 0.114, 0.052), steel)
        cylinder(stage, root + f'/Pivot{j}', (x, -0.471, 0.221), 0.021, 0.074, steel, 'X')
        points = [(x, -0.471, 0.219), (x, -0.579, 0.665)]
        points += [
            (s * (0.17 + 0.088 * math.cos(t)), -0.579 - 0.021 * math.sin(t), 0.665 + 0.088 * math.sin(t))
            for t in np.linspace(0.1, math.pi / 2, 14)
        ]
        tube(stage, root + f'/Handle{j}', points, 0.028, steel)
    cylinder(stage, root + '/Crossbar', (0, -0.455, 0.225), 0.009, 0.516, steel, 'X')
    brace = box(stage, root + '/Brace', (0, -0.526, 0.453), (0.495, 0.018, 0.124), deck)
    translate, scale = brace.GetOrderedXformOps()
    tilt = brace.AddRotateXOp()
    tilt.Set(13.6)
    brace.SetXformOpOrder([translate, tilt, scale])
    cylinder(stage, root + '/Grip', (0, -0.60, 0.753), 0.018, 0.342, rubber, 'X')
    for i in range(23):
        cylinder(stage, root + f'/Rib{i}', ((i - 11) * 0.014, -0.60, 0.753), 0.019, 0.003, red, 'X')
