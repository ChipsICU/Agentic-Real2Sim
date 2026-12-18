"""Recover the materials lost when baking the Blender procedural nodes to USD."""

import os
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdLux, UsdShade

from .details import box, finish

TEXTURES = Path(__file__).resolve().parents[2] / 'assets/environments/company/model/textures'


def texture(stage, path, name, image, gain, roughness):
    mat = finish(stage, path, name, (0.35, 0.35, 0.35), rough=roughness)
    root = str(mat.GetPath())
    surf = UsdShade.Shader.Get(stage, root + '/Surface')
    uv = UsdShade.Shader.Define(stage, root + '/UV')
    uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    tex = UsdShade.Shader.Define(stage, root + '/Albedo')
    tex.CreateIdAttr('UsdUVTexture')
    asset = os.path.relpath(TEXTURES / image, Path(stage.GetRootLayer().realPath).parent)
    tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(asset)
    tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set((*gain, 1.0))
    for axis in 'ST':
        tex.CreateInput('wrap' + axis, Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
    surf.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(), 'rgb')
    return mat


def planar(mesh, axes, scale, offset, material):
    pts = np.asarray(mesh.GetPointsAttr().Get())
    coords = pts[:, axes] / np.asarray(scale) + offset
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex')
    primvar.Set(np.asarray(coords, dtype='f'))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def finishes(stage, path):
    def surface(name):
        mat = stage.GetPrimAtPath(path + '/_materials/' + name)
        return UsdShade.Shader(mat.GetChildren()[0])

    # Blender transmission weights do not survive PreviewSurface export.
    for name, opacity in [
        ('Low_iron_safety_glass', 0.035),
        ('Smoke_acid_etch', 0.31),
        ('Satin_privacy_film', 0.39),
    ]:
        if stage.GetPrimAtPath(path + '/_materials/' + name):
            surface(name).GetInput('opacity').Set(opacity)
    glazing(stage, path)
    surface('Reflective_night_glass').GetInput('metallic').Set(0.84)
    surface('Grout').GetInput('diffuseColor').Set((0.23, 0.23, 0.23))
    porcelain = texture(stage, path, 'Porcelain', 'porcelain.png', (0.66, 0.69, 0.71), 0.33)
    lobby = texture(stage, path, 'HallFloor', 'porcelain.png', (0.54, 0.55, 0.57), 0.25)
    marble = texture(stage, path, 'Marble', 'marble.png', (1.0, 1.0, 1.0), 0.25)
    window = texture(stage, path, 'Window', 'night.png', (0.36, 0.38, 0.41), 0.105)
    glass = UsdShade.Shader.Get(stage, str(window.GetPath()) + '/Surface')
    glass.GetInput('metallic').Set(0.49)
    glass.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
        UsdShade.Shader.Get(stage, str(window.GetPath()) + '/Albedo').ConnectableAPI(), 'rgb'
    )
    for prim in list(stage.GetPrimAtPath(path).GetChildren()):
        name = prim.GetName()
        if name.startswith(('Reflected_city_strip', 'Monitor', 'Display', 'Screen_support', 'Keyboard')):
            prim.SetActive(False)
        elif name.startswith(('Porcelain_tile', 'Night_window', 'Return_glass', 'End_window', 'Quartz_')):
            mesh = UsdGeom.Mesh(prim.GetChildren()[0])
            x, y, z = prim.GetAttribute('xformOp:translate').Get()
            if name.startswith('Porcelain_tile'):
                planar(mesh, [0, 1], (1.52, 1.52), (x / 1.52, y / 1.52), porcelain if y < 5 else lobby)
            elif name.startswith('Quartz'):
                axes = [1, 2] if 'return' in name else [0, 1] if 'counter' in name else [0, 2]
                planar(mesh, axes, (1.95, 1.95), (0.5, 0.5), marble)
            else:
                planar(
                    mesh,
                    [1 if name.startswith('Return') else 0, 2],
                    (5.0, 3.0),
                    (0.5 + x / 5, 0.5),
                    window,
                )

    # Reception drawers and the row of sockets visible from behind the counter.
    root = path + '/Counter'
    UsdGeom.Xform.Define(stage, root)
    white = finish(stage, path, 'Enamel', (0.71, 0.71, 0.68), rough=0.34)
    nickel = UsdShade.Material.Get(stage, path + '/_materials/Brushed_nickel')
    black = UsdShade.Material.Get(stage, path + '/_materials/Powdercoat')
    box(stage, root + '/Panel', (0.66, 4.902, 0.94), (5.23, 0.08, 0.31), white)
    for i in range(9):
        x = -1.54 + i * 0.544
        box(stage, root + f'/Socket{i}', (x, 4.851, 0.922), (0.09, 0.024, 0.089), white)
        for n in range(2):
            box(
                stage,
                root + f'/Pin{i}_{n}',
                (x - 0.013 + 0.026 * n, 4.838, 0.922),
                (0.005, 0.003, 0.013),
                black,
            )
    box(stage, root + '/Cabinet', (2.73, 4.56, 0.37), (1.04, 0.77, 0.74), white)
    for i in range(2):
        x = 2.47 + 0.52 * i
        for j, (z, h) in enumerate([(0.299, 0.519), (0.625, 0.123)]):
            box(stage, root + f'/Front{i}_{j}', (x, 4.154, z), (0.514, 0.039, h), white)
            box(stage, root + f'/Pull{i}_{j}', (x, 4.12, z + 0.29 * h), (0.13, 0.028, 0.014), nickel)
    # The only visible monitor in the recording sits at the far end.
    box(stage, root + '/Screen', (-1.27, 4.58, 1.02), (0.51, 0.04, 0.32), black)
    box(stage, root + '/Stem', (-1.27, 4.58, 0.83), (0.04, 0.034, 0.11), nickel)
    box(stage, root + '/Foot', (-1.27, 4.58, 0.79), (0.22, 0.155, 0.015), black)
    box(
        stage,
        root + '/Tissue',
        (0.02, 4.67, 0.849),
        (0.244, 0.14, 0.133),
        finish(stage, path, 'Teal', (0.06, 0.36, 0.37)),
    )
    box(stage, root + '/Paper', (0.02, 4.65, 0.941), (0.12, 0.015, 0.052), white)
    # Fill the dark return above the glazed back wall.
    box(stage, root + '/Return', (-2.7, 4.0, 1.37), (0.09, 1.89, 2.74), black)
    light = UsdLux.RectLight.Define(stage, root + '/Track')
    light.AddTranslateOp().Set((0.65, 3.74, 2.56))
    light.CreateWidthAttr(5.6)
    light.CreateHeightAttr(0.12)
    light.CreateIntensityAttr(1600.0)

    # Replace the projecting lever in the hallway with the flush service hatch.
    for name in [
        'Steel_reveal_001',
        'Door_leaf_001',
        'Backplate_001',
        'Lever_001',
        'Hinge_003',
        'Hinge_004',
        'Hinge_005',
    ]:
        stage.GetPrimAtPath(path + '/' + name).SetActive(False)
    hatch = path + '/Services'
    frame = UsdGeom.Xform.Define(stage, hatch)
    frame.AddTranslateOp().Set((4.12, 7.653, 0.0))
    frame.AddRotateZOp().Set(1.089)
    enamel = finish(stage, path, 'ServiceDoor', (0.49, 0.465, 0.34), rough=0.29)
    box(stage, hatch + '/Reveal', (0, 0, 1.147), (1.15, 0.067, 2.275), nickel)
    for j, x in enumerate([-0.272, 0.272]):
        box(stage, hatch + f'/Panel{j}', (x, -0.045, 1.15), (0.54, 0.035, 2.2), enamel)
        for k in range(3):
            box(
                stage,
                hatch + f'/Hinge{j}_{k}',
                (x * 1.94, -0.073, 0.21 + k * 0.93),
                (0.019, 0.017, 0.073),
                nickel,
            )
    box(stage, hatch + '/Lock', (-0.054, -0.07, 1.08), (0.036, 0.016, 0.044), nickel)
    box(stage, hatch + '/Keyhole', (-0.054, -0.079, 1.08), (0.008, 0.005, 0.017), black)

    # Bounce from the pale corridor walls and the long strip behind the desk.
    for i, (x, y, width, depth, intensity) in enumerate(
        [
            (-6.0, 6.15, 12.0, 1.05, 286.0),
            (6.0, 6.43, 12.0, 1.05, 270.0),
            (18.0, 6.69, 12.0, 1.05, 258.0),
            (16.92, 12.3, 1.0, 8.3, 222.0),
            (1.4, 3.96, 4.4, 0.85, 310.0),
        ]
    ):
        strip = UsdLux.RectLight.Define(stage, path + f'/Bounce_{i}')
        strip.AddTranslateOp().Set((x, y, 2.56))
        strip.CreateWidthAttr(width)
        strip.CreateHeightAttr(depth)
        strip.CreateIntensityAttr(intensity)
        strip.CreateColorAttr((0.87, 0.94, 1.0))
        strip.CreateSpecularAttr(0.025)
    # In the recording, the corridor ends have blinds above the handrails.
    metallic_blind = finish(stage, path, 'Roller', (0.23, 0.24, 0.28))
    for i, (u, v) in enumerate([(-12.23, 6.12), (23.84, 6.78)]):
        box(stage, path + f'/Blind{i}', (u, v, 2.466), (0.018, 2.49, 0.76), metallic_blind)
        box(stage, path + f'/Hem{i}', (u, v, 2.09), (0.038, 2.49, 0.037), nickel)

    # Bronze-edged glass table in front of the sofa at the corridor end.
    wood = finish(stage, path, 'Walnut', (0.031, 0.023, 0.022), rough=0.2)
    box(stage, path + '/CoffeeTable', (22.65, 7.36, 0.413), (0.608, 1.04, 0.036), wood)
    for i, x in enumerate([22.37, 22.93]):
        for j, y in enumerate([6.86, 7.86]):
            box(stage, path + f'/CoffeeLeg{i}_{j}', (x, y, 0.203), (0.037, 0.038, 0.406), nickel)
        box(stage, path + f'/CoffeeBrace{i}', (x, 7.36, 0.027), (0.036, 1.04, 0.038), nickel)


def glazing(stage, path):
    mat = UsdShade.Material.Get(stage, path + '/_materials/Low_iron_safety_glass')
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/ThinGlass')
    asset = TEXTURES.parent / 'materials/window_glass.mdl'
    shader.SetSourceAsset(
        Sdf.AssetPath(os.path.relpath(asset, Path(stage.GetRootLayer().realPath).parent)), 'mdl'
    )
    shader.SetSourceAssetSubIdentifier('window_glass', 'mdl')
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    for prim in list(stage.GetPrimAtPath(path).GetChildren()):
        if prim.GetName().startswith(('Shadow_behind_glazing', 'Office_skirting')):
            prim.SetActive(False)
        elif prim.GetName().startswith(('Glass_partition', 'Entrance_glass_leaf')):
            # One thin dielectric interface per leaf. A closed box would
            # double the Fresnel reflections and consume two RTX bounces.
            source = next(child for child in prim.GetChildren() if child.IsA(UsdGeom.Mesh))
            points = np.asarray(UsdGeom.Mesh(source).GetPointsAttr().Get())
            x, _, z = map(float, np.ptp(points, axis=0) / 2)
            source.SetActive(False)
            pane = UsdGeom.Mesh.Define(stage, prim.GetPath().AppendChild('Pane'))
            pane.CreatePointsAttr([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)])
            pane.CreateFaceVertexCountsAttr([4])
            pane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            pane.CreateDoubleSidedAttr(True)
            pane.CreateSubdivisionSchemeAttr('none')
            UsdShade.MaterialBindingAPI.Apply(pane.GetPrim()).Bind(mat)
    # Approximate the visible unlit offices behind the translucent film.
    wall = finish(stage, path, 'OfficeWall', (0.245, 0.25, 0.243))
    desk = finish(stage, path, 'OfficeDesk', (0.42, 0.405, 0.37))
    carpet = finish(stage, path, 'OfficeFloor', (0.098, 0.084, 0.074))
    frame = finish(stage, path, 'OfficeFrame', (0.025, 0.026, 0.029))
    for i, (lo, hi) in enumerate([(-12.46, -2.96), (6.02, 24.06)]):
        root = path + f'/Office{i}'
        group = UsdGeom.Xform.Define(stage, root)
        group.AddTranslateOp().Set((lo, 4.965 + 0.019 * lo, 0.0))
        group.AddRotateZOp().Set(1.089)
        w = hi - lo
        box(stage, root + '/Floor', (w / 2, -1.79, -0.022), (w, 3.58, 0.042), carpet)
        box(stage, root + '/Ceiling', (w / 2, -1.79, 2.86), (w, 3.58, 0.07), wall)
        box(stage, root + '/Wall', (w / 2, -3.55, 1.43), (w, 0.09, 2.86), wall)
        count = round(w / 4.3)
        for j, x in enumerate(np.linspace(0, w, count + 1)):
            box(stage, root + f'/Divider{j}', (x, -1.8, 1.43), (0.08, 3.47, 2.86), wall)
            if j == count:
                break
            mid = x + w / (2 * count)
            box(stage, root + f'/Desk{j}', (mid, -1.41, 0.728), (2.48, 0.76, 0.046), desk)
            for k, s in enumerate([-1, 1]):
                box(
                    stage, root + f'/Leg{j}_{k}', (mid + s * 1.08, -1.41, 0.36), (0.095, 0.69, 0.72), desk
                )
                box(
                    stage,
                    root + f'/Screen{j}_{k}',
                    (mid + s * 0.62, -1.56, 0.98),
                    (0.51, 0.053, 0.31),
                    frame,
                )
                box(
                    stage,
                    root + f'/Stand{j}_{k}',
                    (mid + s * 0.62, -1.56, 0.79),
                    (0.05, 0.05, 0.1),
                    frame,
                )
            box(stage, root + f'/Unit{j}', (mid - 0.71, -1.41, 0.315), (0.46, 0.61, 0.63), desk)
            for k in range(5):
                angle = k * np.pi * 0.4
                box(
                    stage,
                    root + f'/Wheel{j}_{k}',
                    (mid + 0.42 + 0.27 * np.cos(angle), -2 + 0.27 * np.sin(angle), 0.052),
                    (0.07, 0.07, 0.1),
                    frame,
                )
                box(
                    stage,
                    root + f'/Spoke{j}_{k}',
                    (mid + 0.42 + 0.14 * np.cos(angle), -2 + 0.14 * np.sin(angle), 0.109),
                    (0.31, 0.04, 0.04),
                    frame,
                    k * 72.0,
                )
            box(stage, root + f'/Post{j}', (mid + 0.42, -2, 0.27), (0.06, 0.06, 0.35), frame)
            box(stage, root + f'/Seat{j}', (mid + 0.42, -2, 0.455), (0.48, 0.48, 0.086), frame)
            box(stage, root + f'/Back{j}', (mid + 0.42, -2.23, 0.686), (0.48, 0.063, 0.57), frame)
            fill = UsdLux.RectLight.Define(stage, root + f'/Light{j}')
            fill.AddTranslateOp().Set((mid, -1.37, 2.72))
            fill.CreateWidthAttr(3.1)
            fill.CreateHeightAttr(1.5)
            fill.CreateIntensityAttr(170.0)
            spill = UsdLux.RectLight.Define(stage, root + f'/Spill{j}')
            spill.AddTranslateOp().Set((mid, -0.48, 0.96))
            spill.CreateWidthAttr(3.3)
            spill.CreateHeightAttr(0.57)
            spill.CreateIntensityAttr(79.0)
            spill.CreateSpecularAttr(0.015)
            fill.CreateSpecularAttr(0.03)
    lobby = UsdLux.RectLight.Define(stage, path + '/VestibuleFill')
    lobby.AddTranslateOp().Set((1.16, 8.91, 2.45))
    lobby.CreateWidthAttr(2.3)
    lobby.CreateHeightAttr(2.1)
    lobby.CreateIntensityAttr(167.0)
    lobby.CreateSpecularAttr(0.05)
