"""Build portable USD layers from the local DISCOVERSE lobby data inside Isaac Sim."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'assets/environments/elevator_lobby/model'
VARIANTS = ('gaussian', 'agent')


def _stage(filename):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(MODEL / filename))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    return stage


def _material(stage, name, color, texture=None):
    from pxr import UsdShade, Sdf

    path = '/World/Looks/' + name
    mat = UsdShade.Material.Get(stage, path)
    if mat:
        return mat
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + '/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.62)
    diffuse = surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f)
    diffuse.Set(tuple(map(float, color)))
    if texture:
        uv = UsdShade.Shader.Define(stage, path + '/UV')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname', Sdf.ValueTypeNames.String).Set('st')
        tex = UsdShade.Shader.Define(stage, path + '/Texture')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./textures/' + texture)
        tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set((*map(float, color), 1.))
        for key in ('wrapS', 'wrapT'):
            tex.CreateInput(key, Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
        diffuse.ConnectToSource(tex.ConnectableAPI(), 'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return mat


def _mesh(stage, path, points, faces, uv):
    from pxr import UsdGeom, Sdf
    import numpy as np

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(faces[0])] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.ravel(faces).tolist())
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'faceVarying')
    st.Set(np.asarray(uv, dtype='f').reshape(-1, 2))
    return mesh


def _common():
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    stage = _stage('shared.usdc')
    layout = json.loads((MODEL / 'placement.json').read_text())
    for name, view in layout['cameras'].items():
        camera = UsdGeom.Camera.Define(stage, '/World/Cameras/' + name)
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view['position']), Gf.Vec3d(*view['target']), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(matrix.GetInverse())
        camera.CreateFocalLengthAttr(10 / math.tan(math.radians(65/2)))
        camera.CreateHorizontalApertureAttr(32.)
        camera.CreateVerticalApertureAttr(20.)
        camera.CreateClippingRangeAttr((.03, 100))
    floor = UsdGeom.Cube.Define(stage, '/World/Ground')
    floor.CreateSizeAttr(2.)
    floor.AddTranslateOp().Set((0., 0., -.05))
    floor.AddScaleOp().Set((10., 10., .05))
    floor.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    for i, distance in enumerate((-3., 0., 3., 6.)):
        light = UsdLux.RectLight.Define(stage, f'/World/CeilingLight_{i}')
        light.AddTranslateOp().Set((-.552704*distance, .83337*distance, 2.95))
        light.CreateHeightAttr(1.6)
        light.CreateWidthAttr(2.2)
        light.CreateIntensityAttr(6200.)
    stage.GetRootLayer().Save()


def build(variant):
    from pxr import Usd, UsdGeom

    if variant not in VARIANTS:
        raise ValueError(variant)
    _common()
    stage = _stage(variant + '.usda')
    stage.GetDefaultPrim().GetReferences().AddReference('./shared.usdc')
    if variant == 'gaussian':
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate('omni.kit.converter.gsplat', True)
        from usd_convert_gsplat import read_ply, write_gaussian_splat_usd
        layout = json.loads((MODEL / 'placement.json').read_text())
        frame = UsdGeom.Xform.Define(stage, '/World/Scan')
        frame.AddTranslateOp().Set((0., 0., layout['floor_offset_m']))
        frame.AddScaleOp().Set((layout['scene_scale'],) * 3)
        # The scan itself emits light in the native path tracer.
        for i in range(4):
            stage.GetPrimAtPath(f'/World/CeilingLight_{i}').GetAttribute('inputs:intensity').Set(2800.)
        for source in ('gs', 'sky'):
            relative = './gaussians/' + source + '.usdc'
            splats = read_ply(str(MODEL / 'gaussians' / (source + '.ply')))
            write_gaussian_splat_usd(splats, str(MODEL / relative), up_axis='Z', prim_name=source)
            # The PLY already carries SH0 colour. Drop the converter's redundant
            # display colour to keep the full-precision layer below 100 MiB.
            layer = Usd.Stage.Open(str(MODEL / relative))
            layer.GetDefaultPrim().RemoveProperty('primvars:displayColor')
            layer.Export(str(MODEL / (relative + '.tmp.usdc')))
            del layer
            (MODEL / (relative + '.tmp.usdc')).replace(MODEL / relative)
            stage.DefinePrim('/World/Scan/' + source).GetReferences().AddReference(relative)
    else:
        from .architecture import architecture
        architecture(stage)
    stage.GetRootLayer().Save()
