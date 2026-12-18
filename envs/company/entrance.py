"""Company entrance surveyed from the two December 17 clips. Building axes in metres."""

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from .details import box, finish
from .finishes import texture
from .fixtures import cylinder


def panel(stage, path, points, material):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(np.asarray(points, dtype='f'))
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr('none')
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex')
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def entrance(stage, path):
    # Retain the original surveyed opening. The four leaves slide in two tracks.
    root = path + '/Entry'
    UsdGeom.Xform.Define(stage, root)

    def mat(name, color, metal=0.0, rough=0.45, glow=None):
        m = finish(stage, path, name, color, metal, rough)
        if glow is not None:
            sh = UsdShade.Shader.Get(stage, str(m.GetPath()) + '/Surface')
            sh.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(glow)
        return m

    def part(name, pos, dims, m, angle=0.0):
        return box(stage, root + '/' + name, pos, dims, m, angle)

    def front(name, x, y, z, w, h, m, sign=1):
        panel(
            stage,
            root + '/' + name,
            [
                (x + sign * u * w, y, z + v * h)
                for u, v in [(0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
            ],
            m,
        )

    def light(name, x, y, z, w, h, power, color=(1.0, 1.0, 1.0)):
        obj = UsdLux.RectLight.Define(stage, root + '/' + name)
        obj.AddTranslateOp().Set((x, y, z))
        obj.CreateWidthAttr(w)
        obj.CreateHeightAttr(h)
        obj.CreateIntensityAttr(power)
        obj.CreateColorAttr(color)
        obj.CreateSpecularAttr(0.1)
        return obj

    backing = mat('Celadon', (0.215, 0.267, 0.246), 0.09, 0.34)
    lettering = mat('BrushedGold', (0.147, 0.086, 0.018), 0.46, 0.37, (0.053, 0.027, 0.004))
    silver = mat('CoolSilver', (0.19, 0.18, 0.199), 0.36, 0.37)
    for p in list(stage.GetPrimAtPath(path).GetChildren()):
        name = p.GetName()
        pos = p.GetAttribute('xformOp:translate')
        if not pos:
            continue
        x, y, z = pos.Get()
        if name.startswith('Glossy_back_glass'):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(backing, UsdShade.Tokens.strongerThanDescendants)
        if 3.12 < y < 3.16 and name.startswith(('Ribbon', 'Turn', 'Medallion', 'Sign')):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                silver if name.startswith('Turn') else lettering, UsdShade.Tokens.strongerThanDescendants
            )
        if (
            name.startswith(
                (
                    'Lobby_',
                    'Lift_',
                    'Entrance_',
                    'Portal_jamb',
                    'Patch_fitting',
                    'Glass_leaf_edge',
                    'Pull_standoff',
                    'Stone_sill',
                    'VestibuleFill',
                    'Track_diffuser',
                    'Recessed_track',
                    'Quartz_fascia',
                    'Quartz_counter',
                    'Quartz_return',
                    'Reception_plinth',
                )
            )
            or (
                7.5 < y < 7.7
                and -0.38 < x < 2.69
                and name.startswith(('Ribbon', 'Medallion', 'Sign', 'Turn'))
            )
            or (7.8 < y < 10.3 and abs(x - 1.16) < 0.1 and name.startswith('Luminaire'))
        ):
            p.SetActive(False)
    dark = mat('BlackChrome', (0.054, 0.051, 0.048), 0.67, 0.18)
    metal = mat('EdgeMetal', (0.44, 0.455, 0.47), 0.62, 0.23)
    shadow = mat('RubberSeal', (0.009, 0.01, 0.011), 0.07, 0.42)
    stone = mat('BeigeTravertine', (0.56, 0.438, 0.302), 0.04, 0.26, (0.058, 0.042, 0.023))
    tile = mat('IvoryLobby', (0.64, 0.55, 0.4), 0.13, 0.095)
    trim = mat('PerimeterStone', (0.205, 0.157, 0.119), 0.09, 0.29)
    bronze = mat('PlaqueEdge', (0.47, 0.297, 0.104), 0.67, 0.3)
    lift = mat('LiftSteel', (0.082, 0.117, 0.128), 0.36, 0.25, (0.041, 0.059, 0.067))
    white = mat('PaintedCeiling', (0.71, 0.706, 0.675), glow=(0.118, 0.115, 0.109))
    led = mat('FrostedTube', (0.9, 0.94, 1.0), glow=(3.0, 3.2, 3.35))
    blue = mat('PositionDisplay', (0.04, 0.2, 0.5), glow=(0.045, 0.43, 1.82))
    clear = UsdShade.Material.Get(stage, path + '/_materials/Low_iron_safety_glass')
    band = texture(stage, path, 'DoorDecal', 'entry_band.png', (0.50, 0.49, 0.47), 0.53)
    band_shader = UsdShade.Shader.Get(stage, str(band.GetPath()) + '/Surface')
    band_shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(0.88)
    band_tex = UsdShade.Shader.Get(stage, str(band.GetPath()) + '/Albedo')
    band_shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
        band_tex.ConnectableAPI(), 'rgb'
    )
    frame = UsdGeom.Xform.Define(stage, root + '/Portal')
    frame.AddTranslateOp().Set((1.16, 7.607, 0.0))
    frame.AddRotateZOp().Set(1.089)
    part('Portal/Cover', (0, 0, 2.537), (3.082, 0.22, 0.29), dark)
    part('Portal/Guide', (0, 0, 2.381), (2.917, 0.099, 0.026), metal)
    part('Portal/Sensor', (0, 0.115, 2.414), (0.14, 0.04, 0.042), shadow)
    part('Portal/Threshold', (0, 0.032, 0.005), (3.07, 0.267, 0.012), trim)
    for i in range(3):
        part(f'Portal/Channel{i}', (0, -0.052 + i * 0.051, 0.013), (2.93, 0.028, 0.007), metal)
    for i in range(4):
        name = f'Portal/Leaf{i}'
        obj = UsdGeom.Xform.Define(stage, root + '/' + name)
        obj.AddTranslateOp().Set(((i - 1.5) * 0.723, 0.024 if i in (1, 2) else -0.024, 0.0))
        front(name + '/Glass', 0, 0, 1.195, 0.721, 2.349, clear)
        front(name + '/Band', 0, 0.0015, 1.144, 0.719, 0.222, band)
        panel(
            stage,
            root + '/' + name + '/InsideBand',
            [
                (-0.359, -0.003, 1.033),
                (0.359, -0.003, 1.033),
                (0.359, -0.003, 1.255),
                (-0.359, -0.003, 1.255),
            ],
            band,
        )
        UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(root + '/' + name + '/InsideBand')).GetPrimvar('st').Set(
            [(1, 0), (0, 0), (0, 1), (1, 1)]
        )
        for k, side in enumerate((-1, 1)):
            inside = (i == 1 and k == 1) or (i == 2 and k == 0)
            part(
                name + f'/Edge{k}',
                (side * 0.358, 0, 1.193),
                (0.014 if inside else 0.003, 0.014, 2.35),
                metal if inside else dark,
            )
        part(name + '/Shoe', (0, 0, 0.023), (0.72, 0.023, 0.015), metal)
        part(name + '/Clamp', (0, 0, 2.363), (0.72, 0.024, 0.022), metal)

    # Warm marble cladding with the two separately rectified brass plaques.
    for j, s in enumerate((-1, 1)):
        part(f'Portal/Jamb{j}', (s * 1.497, 0, 1.218), (0.101, 0.221, 2.44), dark)
        # Local +Y points out of the company. Each plaque is mounted on
        # the inward face of a return, at right angles to the sliding leaves.
        side = f'Portal/Return{j}'
        wall = UsdGeom.Xform.Define(stage, root + '/' + side)
        wall.AddTranslateOp().Set((s * 1.55, 0.475, 0.0))
        wall.AddRotateZOp().Set(s * 90.0)
        for iz in range(4):
            z = 0.35 + 0.7 * iz
            part(f'{side}/Tile{iz}', (0, -0.035, z), (0.77, 0.07, 0.698), stone)
            # Continue the stone finish around the outer corner up to the lift bank.
            for ix in range(2):
                part(
                    f'Portal/Stone{j}_{ix}_{iz}',
                    (s * (1.9675 + ix * 0.695), 0.825, z),
                    (0.694, 0.07, 0.698),
                    stone,
                )
        tag = 'company' if s == 1 else 'committee'
        plaque = texture(stage, path, 'Plaque' + str(j), tag + '.png', (1.0, 1.0, 1.0), 0.32)
        part(side + '/Plate', (0, 0.012, 1.748), (0.665, 0.024, 0.445), bronze)
        front(side + '/Face', 0, 0.025, 1.748, 0.656, 0.436, plaque)
        x = 1.16 + s * 2.94
        part(f'Side{j}', (x, 10.27, 1.4), (0.054, 5.06, 2.8), stone)
        part(f'Skirting{j}', (x - s * 0.037, 10.3, 0.057), (0.03, 5.08, 0.114), trim)
        for k, cy in enumerate((9.29, 11.62)):
            key = f'Lift{j}_{k}'
            part(key + 'Portal', (x - s * 0.056, cy, 1.16), (0.102, 1.49, 2.32), lift)
            for m, side in enumerate((-1, 1)):
                part(
                    key + f'Door{m}',
                    (x - s * 0.112, cy + side * 0.304, 1.086),
                    (0.026, 0.603, 2.172),
                    lift,
                )
                part(
                    key + f'Edge{m}',
                    (x - s * 0.138, cy + side * 0.631, 1.086),
                    (0.07, 0.035, 2.172),
                    lift,
                )
            part(key + 'Sill', (x - s * 0.198, cy, 0.007), (0.15, 1.27, 0.015), metal)
            yp = cy + (0.907 if k == 0 else -0.907)
            part(key + 'ButtonRail', (x - s * 0.051, yp, 1.249), (0.026, 0.118, 0.592), metal)
            part(key + 'Screen', (x - s * 0.067, yp, 1.36), (0.012, 0.067, 0.169), blue)
            cylinder(
                stage, root + '/' + key + 'Call', (x - s * 0.074, yp, 1.11), 0.022, 0.018, shadow, 'X'
            )
        cylinder(stage, root + f'Bin{j}', (x - s * 0.238, 10.48, 0.303), 0.148, 0.606, metal)
        cylinder(stage, root + f'Opening{j}', (x - s * 0.238, 10.48, 0.607), 0.121, 0.006, shadow)
        part(f'Portal/Switch{j}', (1.664 + j * 0.425, -0.092, 1.283), (0.094, 0.024, 0.096), white)
        part(f'Portal/Key{j}', (1.664 + j * 0.425, -0.109, 1.283), (0.065, 0.012, 0.058), metal)
    way = texture(stage, path, 'Wayfinding', 'entry_exit.png', (1.0, 1.0, 1.0), 0.38)
    part('ExitMount', (-0.708, 7.546, 0.414), (0.35, 0.04, 0.156), shadow)
    front('ExitMark', -0.708, 7.524, 0.414, 0.345, 0.151, way, -1)
    floor = mat('LobbyPorcelain', (0.465, 0.392, 0.265), 0.055, 0.23)
    for obj in list(stage.GetPrimAtPath(path).GetChildren()):
        if obj.GetName().startswith('Porcelain_tile'):
            x, y, _ = obj.GetAttribute('xformOp:translate').Get()
            if 5.05 < y < 7.65 and -2.3 < x < 4.1:
                UsdShade.MaterialBindingAPI.Apply(obj).Bind(
                    floor, UsdShade.Tokens.strongerThanDescendants
                )
    part('Landing', (1.16, 10.27, -0.037), (5.886, 5.17, 0.073), trim)
    for i in range(5):
        for j in range(5):
            part(
                f'Floor{i}_{j}',
                (1.16 + (i - 2) * 1.083, 8.22 + j * 1.011, -0.012),
                (1.081, 1.009, 0.026),
                tile,
            )
    part('Ceiling', (1.16, 10.26, 2.838), (5.91, 5.22, 0.09), white)
    part('Opposite', (1.16, 12.83, 1.4), (5.89, 0.11, 2.8), stone)
    for i in range(4):
        x = 1.16 + (i - 1.5) * 0.736
        part(f'FarPane{i}', (x, 12.755, 1.187), (0.727, 0.051, 2.374), lift)
        part(f'FarFilm{i}', (x, 12.723, 1.19), (0.728, 0.012, 0.88), metal)
    for j in range(5):
        y = 8.07 + j * 1.03
        for k, x in enumerate((-0.05, 1.16, 2.37)):
            cylinder(stage, root + f'Spot{j}_{k}', (x, y, 2.789), 0.057, 0.018, led)
        light(f'Diffuse{j}', 1.16, y, 2.76, 3.73, 0.66, 256.0, (1.0, 0.88, 0.69))
    for i, s in enumerate((-1, 1)):
        part(f'AirSlot{i}', (1.16 + s * 1.06, 10.29, 2.782), (0.138, 4.89, 0.021), metal)
        for k in range(4):
            part(
                f'AirFin{i}_{k}',
                (1.16 + s * 1.06 - 0.048 + 0.032 * k, 10.29, 2.769),
                (0.016, 4.88, 0.009),
                shadow,
            )

    # Sloping stone returns, continuous top, recessed toe and suspended light.
    quartz = texture(stage, path, 'ReceptionVeins', 'entry_stone.jpg', (0.63, 0.58, 0.49), 0.31)
    part('Toe', (0.66, 4.824, 0.051), (5.515, 0.46, 0.102), metal)
    part('DeskCore', (0.66, 4.991, 0.591), (5.243, 0.172, 1.01), white)
    panel(
        stage,
        root + '/Veins',
        [(3.685, 5.106, 0.074), (-2.365, 5.106, 0.074), (-2.014, 5.106, 1.106), (3.334, 5.106, 1.106)],
        quartz,
    )
    for i, s in enumerate((-1, 1)):
        verts = [
            (0.66 + s * dx, y, z) for dx, z in [(3.025, 0.074), (2.674, 1.106)] for y in (4.454, 5.106)
        ]
        panel(stage, root + f'/DeskEnd{i}', [verts[k] for k in (0, 1, 3, 2)], quartz)
        panel(
            stage,
            root + f'/InnerEnd{i}',
            [(x - s * 0.041, y, z) for x, y, z in [verts[k] for k in (0, 1, 3, 2)]],
            quartz,
        )
        panel(
            stage,
            root + f'/EndTrim{i}',
            [
                verts[0],
                (verts[0][0] - s * 0.041, 4.454, 0.074),
                (verts[2][0] - s * 0.041, 4.454, 1.106),
                verts[2],
            ],
            quartz,
        )
        part(f'Return{i}', (0.66 + s * 2.644, 4.612, 1.112), (0.054, 0.36, 0.091), white)
    part('Top', (0.66, 4.954, 1.114), (5.361, 0.341, 0.045), white)
    soffit = mat('CanopyWhite', (0.65, 0.65, 0.65), glow=(0.35, 0.34, 0.329))
    for obj in stage.GetPrimAtPath(path).GetChildren():
        if obj.GetName().startswith(('Reception_canopy', 'Ceiling')):
            UsdShade.MaterialBindingAPI.Apply(obj).Bind(soffit, UsdShade.Tokens.strongerThanDescendants)
    part('Pendant', (1.96, 4.11, 2.204), (2.805, 0.052, 0.053), shadow)
    part('Diffuser', (1.96, 4.11, 2.173), (2.796, 0.046, 0.017), led)
    for i, x in enumerate((0.614, 1.96, 3.306)):
        cylinder(stage, root + f'Cable{i}', (x, 4.11, 2.46), 0.003, 0.472, dark)
    light('BarLight', 1.96, 4.11, 2.153, 2.4, 0.055, 285.0)
    glow = light('Halo', 2.09, 3.49, 1.892, 1.41, 0.358, 285.0)
    glow.AddRotateXOp().Set(-90.0)
    stage.GetPrimAtPath(path + '/Counter/Track').GetAttribute('inputs:intensity').Set(540.0)
    for i in range(5):
        part(f'CeilingVent{i}', (2.99, 5.36 + 0.029 * i, 2.862), (1.54, 0.014, 0.019), shadow)
    for i in range(5):
        part(f'Joint{i}', (-1.655 + i * 1.09, 3.106, 1.348), (0.003, 0.003, 2.68), metal)
    # Printed square-dot map on the right-hand glass panel.
    dots = mat('MapInk', (0.347, 0.381, 0.359), 0.1, 0.26)
    shapes = [
        [
            (0, 1),
            (0.12, 1.13),
            (0.38, 1.14),
            (0.46, 1.06),
            (0.5, 1.14),
            (0.76, 1.2),
            (0.68, 0.99),
            (0.55, 1.01),
            (0.61, 0.9),
            (0.48, 0.76),
            (0.41, 0.674),
            (0.34, 0.766),
            (0.32, 0.57),
            (0.176, 0.788),
            (0.111, 0.924),
            (0, 0.893),
        ],
        [
            (0.33, 0.603),
            (0.47, 0.54),
            (0.615, 0.415),
            (0.514, 0.203),
            (0.373, 0),
            (0.37, 0.282),
            (0.304, 0.457),
        ],
    ]
    pts = []
    for poly in shapes:
        for x in np.arange(0, 0.8, 0.019):
            for z in np.arange(0, 1.22, 0.019):
                if (
                    sum(
                        (a[1] > z) != (b[1] > z) and x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]
                        for a, b in zip(poly, poly[1:] + poly[:1])
                    )
                    % 2
                ):
                    pts.extend(
                        [
                            (-0.645 - x + u, 3.112, 1.255 + z + v)
                            for u, v in [
                                (0.006, -0.006),
                                (-0.006, -0.006),
                                (-0.006, 0.006),
                                (0.006, 0.006),
                            ]
                        ]
                    )
    ink = UsdGeom.Mesh.Define(stage, root + '/America')
    ink.CreatePointsAttr(np.asarray(pts, dtype='f'))
    ink.CreateFaceVertexCountsAttr([4] * (len(pts) // 4))
    ink.CreateFaceVertexIndicesAttr(list(range(len(pts))))
    ink.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(ink.GetPrim()).Bind(dots)
    # Storage visible on the left of the desk in the inward-facing shot.
    kraft = mat('Kraft', (0.249, 0.131, 0.064))
    tape = mat('Tape', (0.346, 0.227, 0.115))
    for j, (x, y, w, d, h) in enumerate(
        [
            (4.55, 3.74, 0.655, 0.486, 0.479),
            (5.23, 3.77, 0.558, 0.57, 0.535),
            (4.95, 4.37, 0.462, 0.411, 0.366),
        ]
    ):
        part(f'Box{j}', (x, y, h / 2), (w, d, h), kraft)
        part(f'Tape{j}', (x, y, h + 0.001), (0.071, d, 0.002), tape)
        part(f'Seam{j}', (x, y + d / 2, h * 0.8), (0.071, 0.002, h * 0.4), tape)


def walkthrough(scene):
    """Independent inspection take. Keep the measured robot replay closed."""
    file = scene.parent / 'entry.usda'
    stage = Usd.Stage.CreateNew(str(file))
    stage.GetRootLayer().subLayerPaths = ['./' + scene.name]
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetFramesPerSecond(30.0)
    stage.SetTimeCodesPerSecond(30.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(360)
    for i, s in [(1, -1), (2, 1)]:
        node = stage.GetPrimAtPath(f'/World/Building/Entry/Portal/Leaf{i}')
        op = UsdGeom.Xformable(node).GetOrderedXformOps()[0]
        initial = op.Get()
        for t in range(0, 361, 3):
            u = min(1.0, max(0.0, (t - 69) / 48), max(0.0, (310 - t) / 48))
            op.Set(initial + Gf.Vec3d(0.71 * s * u * u * (3 - 2 * u), 0, 0), t)
    cam = UsdGeom.Camera.Define(stage, '/World/Building/Entry/Walk')
    cam.CreateHorizontalApertureAttr(32.0)
    cam.CreateVerticalApertureAttr(18.0)
    cam.CreateClippingRangeAttr((0.024, 50.0))
    op = cam.AddTransformOp()
    keys = np.array(
        [
            [0, 1.24, 9.94, 1.53, 1.35, 4.21, 1.22, 24.0],
            [70, 1.24, 9.19, 1.46, 1.24, 4.21, 1.07, 24.0],
            [128, 1.23, 8.55, 1.48, 1.35, 4.0, 1.49, 24.0],
            [220, 1.49, 6.67, 1.52, 2.17, 3.12, 1.61, 23.0],
            [280, 1.47, 6.4, 1.52, 1.21, 3.12, 1.56, 23.0],
            [360, 1.6, 6.29, 1.52, 2.22, 3.12, 1.69, 23.0],
        ]
    )
    for t in range(361):
        v = [float(np.interp(t, keys[:, 0], col)) for col in keys.T[1:]]
        op.Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*v[:3]), Gf.Vec3d(*v[3:6]), Gf.Vec3d.ZAxis()).GetInverse(), t
        )
        cam.CreateFocalLengthAttr().Set(v[6], t)
    stage.GetRootLayer().Save()
