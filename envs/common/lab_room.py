"""Reference-conditioned laboratory, authored only in the task composition layer.

World axes: +Y faces the sofa, +X faces the windows, +Z is up. Room
measurements and illuminance are estimates from images, not a survey.
"""
import math
import json
import os
import re
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

ROOT = '/World/Lab'
REVISION = 'reference-lab-v3-ceiling'
TEXTURES = Path(__file__).resolve().parents[2] / 'assets/environments/lab_room/model/textures'
LIGHTING_DEFAULTS = {
    # Ceiling fixtures drive both illumination and table reflections. Values
    # assume the shared ACES / ISO 600 setup, as in the conveyor renderer.
    'ceiling_intensity': 12000,
    'ceiling_front_ratio': .12,
    'ceiling_temperature_k': 6000,
    'window_intensity': 350,
    'window_blind_intensity': 120,
    'window_temperature_k': 6500,
    'ambient_intensity': 8,
    'table_roughness_scale': .52,
    'table_albedo_scale': .23,
    'ceiling_diffuse': .85,
    'ceiling_specular': .70,
    'window_diffuse': .24,
    'window_specular': .20,
    'exterior_emission': .16,
}


def linear(rgb):
    a = np.asarray(rgb, dtype=float)
    return tuple(np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4))


class Room:
    def __init__(self, stage):
        self.stage = stage
        self.materials = {}
        UsdGeom.Xform.Define(stage, ROOT)

    def material(self, name, color, roughness=.6, metallic=0, texture=None, roughmap=None, opacity=1, emission=0):
        path = f'{ROOT}/Materials/{name}'
        mat = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + '/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*linear(color)))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)
        if emission:
            shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c*emission for c in linear(color)]))
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        if texture or roughmap:
            uv = UsdShade.Shader.Define(self.stage, path + '/UV')
            uv.CreateIdAttr('UsdPrimvarReader_float2')
            uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            for filename, input_name, channel, color_space in [(texture, 'diffuseColor', 'rgb', 'sRGB'), (roughmap, 'roughness', 'r', 'raw')]:
                if filename is None:
                    continue
                tex = UsdShade.Shader.Define(self.stage, path + '/' + input_name)
                tex.CreateIdAttr('UsdUVTexture')
                asset = os.path.relpath(TEXTURES / filename, Path(self.stage.GetRootLayer().realPath).parent)
                tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(asset)
                tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(color_space)
                tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
                tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
                tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
                shader.GetInput(input_name).ConnectToSource(tex.ConnectableAPI(), channel)
                if emission and input_name == 'diffuseColor':
                    tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(emission,emission,emission,1))
                    shader.GetInput('emissiveColor').ConnectToSource(tex.ConnectableAPI(), channel)
        self.materials[name] = mat
        return mat

    def bind(self, prim, material):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[material])

    def box(self, name, pos, size, material, bevel=0):
        path = ROOT + '/' + re.sub(r'[^A-Za-z0-9_/]', '_', name)
        if bevel:
            # Project a face grid onto a rounded cuboid. Explicit smooth normals
            # preserve flat upholstery panels and rounded silhouette edges.
            h = np.asarray(size) / 2
            r = min(bevel, float(h.min()) * .95)
            points, normals, uv, indices = [], [], [], []
            for axis in range(3):
                a, b = (axis + 1) % 3, (axis + 2) % 3
                for sign in [-1, 1]:
                    coords = [np.r_[np.linspace(-h[k], -h[k]+r, 4), np.linspace(h[k]-r, h[k], 4)] for k in [a,b]]
                    offset = len(points)
                    for u in coords[0]:
                        for v in coords[1]:
                            q = np.zeros(3); q[axis] = sign*h[axis]; q[a] = u; q[b] = v
                            center = np.clip(q, -h+r, h-r)
                            normal = q-center; normal /= np.linalg.norm(normal)
                            points.append(tuple(center+r*normal+pos))
                            normals.append(tuple(normal)); uv.append((u/size[a]+.5, v/size[b]+.5))
                    for i in range(7):
                        for j in range(7):
                            quad = [offset+i*8+j, offset+(i+1)*8+j, offset+(i+1)*8+j+1, offset+i*8+j+1]
                            indices.extend(quad if sign > 0 else quad[::-1])
            mesh = UsdGeom.Mesh.Define(self.stage, path)
            mesh.CreatePointsAttr(points)
            mesh.CreateFaceVertexCountsAttr([4]*(len(indices)//4))
            mesh.CreateFaceVertexIndicesAttr(indices)
            mesh.CreateNormalsAttr(normals)
            mesh.SetNormalsInterpolation('vertex')
            mesh.CreateSubdivisionSchemeAttr('none')
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex').Set(uv)
            prim = mesh.GetPrim()
        else:
            cube = UsdGeom.Cube.Define(self.stage, path)
            cube.CreateSizeAttr(1)
            cube.AddTranslateOp().Set(Gf.Vec3d(*pos))
            cube.AddScaleOp().Set(Gf.Vec3f(*size))
            prim = cube.GetPrim()
        self.bind(prim, material)
        return prim

    def quad(self, name, points, material, uv=None):
        mesh = UsdGeom.Mesh.Define(self.stage, ROOT + '/' + name)
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex').Set(uv or [(0,0),(1,0),(1,1),(0,1)])
        self.bind(mesh.GetPrim(), material)
        return mesh

    def cylinder(self, name, pos, radius, height, material, axis='Z'):
        obj = UsdGeom.Cylinder.Define(self.stage, ROOT + '/' + re.sub(r'[^A-Za-z0-9_/]', '_', name))
        obj.CreateRadiusAttr(radius); obj.CreateHeightAttr(height); obj.CreateAxisAttr(axis)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        self.bind(obj.GetPrim(), material)
        return obj

    def cable(self, name, points, radius, material):
        obj = UsdGeom.BasisCurves.Define(self.stage, ROOT + '/' + re.sub(r'[^A-Za-z0-9_/]', '_', name))
        obj.CreateTypeAttr('linear'); obj.CreateCurveVertexCountsAttr([len(points)])
        obj.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        obj.CreateWidthsAttr([radius*2]); obj.SetWidthsInterpolation('constant')
        self.bind(obj.GetPrim(), material)
        return obj

    def light(self, name, pos, target, width, height, intensity, temperature):
        obj = UsdLux.RectLight.Define(self.stage, f'{ROOT}/Lights/{name}')
        obj.CreateWidthAttr(width); obj.CreateHeightAttr(height)
        obj.CreateIntensityAttr(intensity)
        obj.CreateEnableColorTemperatureAttr(True)
        obj.CreateColorTemperatureAttr(temperature)
        up = Gf.Vec3d(0,1,0) if abs(pos[2]-target[2]) > 2 else Gf.Vec3d(0,0,1)
        obj.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*pos),Gf.Vec3d(*target),up).GetInverse())
        return obj


def bind_table(room, lighting):
    room.material('table', (.1, .25, .21), .64, texture='table_color.png', roughmap='table_roughness.png')
    for channel, setting in [('roughness', 'table_roughness_scale'), ('diffuseColor', 'table_albedo_scale')]:
        shader = UsdShade.Shader.Get(room.stage, ROOT + '/Materials/table/' + channel)
        scale = lighting[setting]
        shader.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale, scale, scale, 1))
    room.bind(room.stage.GetPrimAtPath('/World/Objects/Table/GreenSurface'), 'table')


def apply(stage, lighting=None, *, company=False):
    lighting = {**LIGHTING_DEFAULTS, **(lighting or {})}
    # Suppress old room and photographic fill lights, while retaining all
    # original table/task meshes and collision shapes.
    old_room = stage.GetPrimAtPath('/World/Objects/Room')
    if old_room:
        old_room.SetActive(False)
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            prim.SetActive(False)
    room = Room(stage)
    if company:
        from envs.company.scene import building

        building(stage, task=True)
        for prim in stage.GetPrimAtPath('/World/Colliders').GetChildren():
            if prim.GetName().startswith('Room_') and prim.GetName() != 'Room_FloorBase':
                prim.SetActive(False)
        bind_table(room, lighting)
        return
    specs = [
        ('wall', (.82,.82,.79), .88, 0), ('ceiling', (.115,.125,.135), .93, 0),
        ('black', (.055,.06,.065), .6, 0), ('frame', (.105,.12,.13), .32, .65),
        ('chrome', (.65,.67,.68), .24, .9), ('white', (.82,.83,.81), .43, 0),
        ('grout', (.58,.57,.55), .95, 0), ('cardboard', (.49,.38,.24), .9, 0),
        ('tape', (.67,.58,.40), .37, 0), ('blue', (.08,.19,.34), .44, 0),
        ('green', (.43,.46,.19), .87, 0), ('gray', (.36,.37,.36), .88, 0),
        ('terracotta', (.48,.22,.14), .84, 0), ('leaf', (.18,.30,.07), .65, 0),
        ('paper', (.87,.87,.82), .9, 0), ('screen', (.025,.032,.040), .25, .15),
        ('red', (.45,.08,.10), .88, 0), ('pale_blue', (.52,.66,.67), .86, 0),
        ('cream', (.80,.78,.66), .82, 0), ('barwood', (.32,.16,.075), .31, 0),
        ('leather', (.15,.16,.16), .42, 0), ('blind', (.36,.38,.40), .92, 0),
    ]
    for name,color,rough,metal in specs:
        room.material(name,color,rough,metal)
    room.material('tile',(.70,.70,.68),.46,texture='tile_color.png')
    room.material('wood',(.71,.66,.54),.57,texture='wood_color.png')
    room.material('fabric',(.18,.18,.18),.87,texture='fabric_color.png')
    room.material('diffuser',(.97,.94,.82),.65,emission=8)
    glass = room.material('glass',(.96,.98,1.0),.03,opacity=.04)
    # RTX needs an explicit thin-walled dielectric for a single glass plane.
    # Keep the USD PreviewSurface network as a portable fallback.
    shader = UsdShade.Shader.Define(stage, str(glass.GetPath()) + '/ThinGlass')
    shader.SetSourceAsset(Sdf.AssetPath(os.path.relpath(TEXTURES.parent / 'materials/window_glass.mdl', Path(stage.GetRootLayer().realPath).parent)), 'mdl')
    shader.SetSourceAssetSubIdentifier('window_glass', 'mdl')
    shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
    glass.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    room.material('outdoor', (1,1,1), 1, texture='exterior_color.png', emission=lighting['exterior_emission'])
    bind_table(room, lighting)
    # Keep the supporting floor at z=0; no additional physics actors.
    room.box('Floor/Grout', (0,1.0,-.028), (8,10,.05), 'grout')
    for i in range(12):
        for j in range(15):
            room.box(f'Floor/Tile_{i}_{j}', (-3.3+i*.6,-3.0+j*.6,-.005), (.598,.598,.01), 'tile', .001)
    room.box('Shell/BackWall',(0,5.08,1.65),(7.2,.15,3.3),'wall')
    room.box('Shell/FrontFascia',(0,4.99,3.04),(7.15,.10,.26),'wall')
    room.box('Shell/WindowFascia',(3.43,.72,3.04),(.22,8.55,.26),'wall')
    room.box('Shell/LeftWall',(-3.6,.75,1.65),(.15,8.7,3.3),'wall')
    room.box('Shell/Ceiling',(0,.75,3.28),(7.2,8.7,.12),'ceiling')
    room.box('Shell/BackSkirting',(0,4.99,.05),(7.1,.025,.10),'frame')
    room.box('Shell/LeftSkirting',(-3.51,.75,.05),(.025,8.5,.1),'frame')
    for y in [-2.6,-.4,1.8,3.3]:
        room.box(f'Ceiling/Beam_{y}',(0,y,3.14),(7.1,.13,.17),'ceiling')
    # Floor-to-ceiling glazing: no opaque spandrel. The far two roller
    # blinds are lowered behind the sofa, as in the room sweep at 0--7 s.
    for j, y in enumerate([-3.5, -2.1, -.7, .7, 2.1, 3.5, 4.9]):
        room.box(f'Windows/Mullion_{j}',(3.49,y,1.49),(.15,.085,2.94),'frame')
        if j == 6:
            continue
        yc = y + .7
        room.quad(f'Windows/Glass_{j}',[(3.53,y+.05,.10),(3.53,y+1.35,.10),
                  (3.53,y+1.35,2.94),(3.53,y+.05,2.94)],'glass')
        # Inset operable sash above the fixed lower glazing.
        for edge in [y+.065,y+1.335]:
            room.box(f'Windows/Sash_{j}_{edge}',(3.435,edge,1.90),(.065,.028,1.82),'frame')
        for z in [1.01, 2.51, 2.85]:
            room.box(f'Windows/SashRail_{j}_{z}',(3.435,yc,z),(.065,1.30,.038),'frame')
        room.cylinder(f'Windows/Handle_{j}',(3.389,y+.18,1.20),.012,.12,'black')
        room.cylinder(f'Windows/Opener_{j}',(3.39,yc,1.13),.006,1.07,'frame','Y')
        blind_bottom = 1.12 if j >= 4 else [2.60, 2.74, 2.66, 2.79][j]
        room.cylinder(f'Windows/Roller_{j}',(3.35,yc,2.88),.036,1.32,'gray','Y')
        room.box(f'Windows/Blind_{j}',(3.32,yc,(2.88+blind_bottom)/2),
                 (.012,1.30,2.88-blind_bottom),'blind')
        room.cylinder(f'Windows/BlindHem_{j}',(3.31,yc,blind_bottom),.013,1.30,'gray','Y')
        room.cable(f'Windows/BlindCord_{j}',[(3.29,y+.06,2.85),(3.29,y+.06,1.21),
                   (3.29,y+.085,1.18),(3.29,y+.11,1.21),(3.29,y+.11,2.85)],.0014,'cream')
        # Luminous opening follows the exposed glazing instead of lighting
        # through the lowered roller blind.
        height = blind_bottom-.14
        window_light = room.light(f'Window_{j}',(3.40,yc,.12+height/2),(0,yc,.12+height/2),
                   1.26,height,lighting['window_intensity'] if j < 4 else lighting['window_blind_intensity'],lighting['window_temperature_k'])
        window_light.GetPrim().CreateAttribute('visibleInPrimaryRay', Sdf.ValueTypeNames.Bool).Set(False)
        window_light.CreateDiffuseAttr(lighting['window_diffuse'])
        window_light.CreateSpecularAttr(lighting['window_specular'])
    for z in [.075, 1.0, 2.96]:
        room.box(f'Windows/Rail_{z}',(3.48,.7,z),(.16,8.48,.065),'frame')
    # Real exterior skyline cropped from an unobstructed video pane; placed
    # outside the room so it does not behave as an opaque white wall.
    room.quad('Exterior/Skyline',[(12,28,-1.2),(12,-26,-1.2),(12,-26,9.8),(12,28,9.8)],'outdoor')
    for z in [.26,.49,.72,.95]:
        room.cylinder(f'Windows/GuardRail_{z}',(3.22,.7,z),.009,8.40,'chrome','Y')
    for j,y in enumerate([-3.45,-2.1,-.7,.7,2.1,3.5,4.85]):
        room.box(f'Windows/GuardPost_{j}',(3.22,y,.56),(.035,.035,1.02),'frame')
    # Long warm-white fixtures, individually segmented, with dark housings.
    for row,y in enumerate([-.9,1.65]):
        room.box(f'Ceiling/Fixture_{row}',(0,y,3.135),(3.68,.36,.06),'frame')
        for col in range(4):
            x=-1.365+.91*col
            room.quad(f'Ceiling/Diffuser_{row}_{col}',[(x-.44,y+.15,3.097),(x+.44,y+.15,3.097),(x+.44,y-.15,3.097),(x-.44,y-.15,3.097)],'diffuser')
            intensity = lighting['ceiling_intensity'] * (lighting['ceiling_front_ratio'] if row == 1 else 1)
            light = room.light(f'Panel_{row}_{col}',(-1.365+.91*col,y,3.094),(-1.365+.91*col,y,0),.88,.30,intensity,lighting['ceiling_temperature_k'])
            light.CreateDiffuseAttr(lighting['ceiling_diffuse'])
            light.CreateSpecularAttr(lighting['ceiling_specular'])
    for i,(x,y) in enumerate([(-2,-1.2),(2,-1.2),(-2,1.6),(2,1.6)]):
        room.box(f'Ceiling/Vent_{i}',(x,y,3.095),(.43,.43,.025),'white')
        for k in range(5):
            size=.36-k*.057
            for side in [-1,1]:
                room.box(f'Ceiling/Vent_{i}_{k}_{side}_x',(x+side*size/2,y,3.07-k*.004),(.015,size,.015),'gray')
                room.box(f'Ceiling/Vent_{i}_{k}_{side}_y',(x,y+side*size/2,3.07-k*.004),(size,.015,.015),'gray')
    for i,y in enumerate([-.35,1.85]):
        room.cable(f'Ceiling/Conduit_{i}',[(-3.48,y,3.20),(2.8,y,3.20),(3.35,y+.35,3.20)],.012,'ceiling')
    for i,(x,y) in enumerate([(-2,-1.2),(2,-1.2),(-2,1.6),(2,1.6)]):
        room.cable(f'Ceiling/VentPull_{i}',[(x+.17,y-.13,3.06),(x+.18,y-.14,2.87)],.003,'red')
    # Front wall: shallow pale cabinets with genuinely recessed open cubbies.
    # Cabinet top is below the foam stack, not a full-height wardrobe.
    room.box('Storage/Back',(0,3.33,.79),(3.96,.035,1.37),'black')
    for z in [.12,.97,1.47]:
        room.box(f'Storage/Shelf_{z}',(0,3.15,z),(3.98,.52,.028),'wood',.005)
    for i in range(7):
        x=-1.98+i*.66
        room.box(f'Storage/Divider_{i}',(x,3.15,.55),(.022,.51,.85),'wood')
        room.box(f'Storage/CubbyDivider_{i}',(x,3.15,1.22),(.022,.51,.48),'black')
        if i == 6:
            continue
        for door in range(2):
            dx=x+.166+door*.326
            room.box(f'Storage/Door_{i}_{door}',(dx,2.879,.55),(.317,.030,.81),'wood',.004)
            room.cylinder(f'Storage/Handle_{i}_{door}',(dx+(.105 if door == 0 else -.105),2.855,.69),.007,.075,'chrome')
        if i in [0,5]:
            room.box(f'Storage/Contents_{i}',(x+.25,3.12,1.045),(.30,.28,.12),'paper' if i == 0 else 'blue',.008)
    # Asymmetric stack: small round stools, grey square cushions, two long
    # olive bolsters to the right. Seams keep these readable as upholstery.
    for i in range(6):
        x=-.63+i*.43
        room.box(f'Storage/Foam_{i}',(x,3.13,1.72),(.415,.48,.46),
                 'pale_blue' if i == 0 else ('red' if i == 5 else 'gray'),.035)
        room.cable(f'Storage/FoamSeam_{i}',[(x-.18,2.885,1.51),(x-.18,2.883,1.91),
                   (x+.18,2.883,1.91),(x+.18,2.885,1.51)],.0015,'cream' if i == 0 else 'gray')
    for i,x in enumerate([-1.48,-1.05,-.61]):
        z=1.71 if i < 2 else 2.18
        room.cylinder(f'Storage/RoundFoam_{i}',(x,3.13,z),.20,.39,'green')
        room.cylinder(f'Storage/RoundFoamBase_{i}',(x,3.13,z-.17),.20,.06,'cream')
    room.box('Storage/UpperGray',(-.18,3.13,2.18),(.41,.48,.43),'gray',.035)
    for i in range(2):
        room.box(f'Storage/FoamLong_{i}',(.92,3.13,2.15+i*.39),(1.78,.53,.37),'green',.045)
        for z in [2.00+i*.39,2.30+i*.39]:
            room.cable(f'Storage/LongSeam_{i}_{z}',[(.09,2.861,z),(1.74,2.861,z)],.002,'green')
    # Two individual armchairs and a wider two-seat sofa.
    for i,(x,w) in enumerate([(-1.38,.73),(-.55,.73),(.70,1.62)]):
        for dx in [-w/2+.08,w/2-.08]:
            for dy in [-.25,.25]:
                room.cylinder(f'Sofa/Leg_{i}_{dx}_{dy}',(x+dx,2.43+dy,.075),.018,.15,'black')
        room.box(f'Sofa/Base_{i}',(x,2.43,.26),(w,.76,.30),'leather',.018)
        room.box(f'Sofa/Seat_{i}',(x,2.30,.44),(w-.10,.58,.15),'leather',.035)
        room.box(f'Sofa/Back_{i}',(x,2.73,.72),(w-.09,.16,.52),'leather',.035)
        for dx in [-w/2+.045,w/2-.045]:
            room.box(f'Sofa/Arm_{i}_{dx}',(x+dx,2.44,.54),(.09,.75,.38),'leather',.02)
        for dx in np.linspace(-w/2+.18,w/2-.18, max(2,round(w/.22))):
            for z in [.68,.81]:
                room.cylinder(f'Sofa/Button_{i}_{dx}_{z}',(x+dx,2.644,z),.009,.004,'black','Y')
    # Low dark coffee tables and objects from the front reference.
    for i,x in enumerate([-.99,.03]):
        room.box(f'Coffee/Top_{i}',(x,1.98,.48),(.97,.5,.045),'black',.012)
        for dx in [-.41,.41]:
            for dy in [-.19,.19]:
                room.box(f'Coffee/Leg_{i}_{dx}_{dy}',(x+dx,1.98+dy,.235),(.036,.036,.47),'black')
        room.box(f'Coffee/Shelf_{i}',(x,1.98,.10),(.9,.46,.025),'black')
    room.box('Coffee/LaptopBase',(-1.08,1.98,.516),(.30,.22,.018),'frame',.004)
    room.box('Coffee/LaptopScreen',(-1.08,2.08,.62),(.30,.018,.20),'screen',.008)
    # Wrinkled light cloth and loose black leads on the left coffee table.
    points=[]
    for iy in range(12):
        for ix in range(16):
            x=-.77+(ix/15-.5)*.37
            y=1.98+(iy/11-.5)*.28
            z=.535+.011*math.sin(ix*1.6+iy*.8)+.006*math.cos(iy*2.1)
            points.append((x,y,z))
    cloth=UsdGeom.Mesh.Define(stage,ROOT+'/Coffee/Cloth')
    cloth.CreatePointsAttr(points)
    cloth.CreateFaceVertexCountsAttr([4]*(11*15))
    cloth.CreateFaceVertexIndicesAttr([v for iy in range(11) for ix in range(15) for v in [iy*16+ix,iy*16+ix+1,(iy+1)*16+ix+1,(iy+1)*16+ix]])
    cloth.CreateSubdivisionSchemeAttr('catmullClark')
    cloth.CreateDoubleSidedAttr(True)
    room.bind(cloth.GetPrim(),'paper')
    room.cable('Coffee/LooseLead',[(-1.1+.22*math.cos(t),1.98+.09*math.sin(t*1.3),.555+.005*math.sin(t)) for t in np.linspace(0,math.tau*2.5,100)],.003,'black')
    for i in range(4):
        room.box(f'Coffee/Paper_{i}',(-.67+i*.025,1.98,.513+i*.003),(.18,.23,.002),'paper')
    room.box('Coffee/Dolly',(.05,1.97,.17),(.54,.32,.065),'white',.016)
    for x in [-.14,.24]:
        for y in [1.83,2.1]:
            room.cylinder(f'Coffee/Caster_{x}_{y}',(x,y,.095),.045,.027,'black','X')
    for i,x in enumerate([.57,.80]):
        room.cylinder(f'Coffee/Dumbbell_{i}',(x,2.02,.12),.095,.13,'black','Y')
        room.cylinder(f'Coffee/DumbbellHub_{i}',(x,1.95,.12),.03,.006,'chrome','Y')
    # Two chrome pedestal tables on the window side.
    for i,(x,y) in enumerate([(1.44,2.47),(2.12,2.58)]):
        room.cylinder(f'Cafe/Base_{i}',(x,y,.018),.23,.036,'chrome')
        room.cylinder(f'Cafe/Post_{i}',(x,y,.53),.026,1.03,'chrome')
        room.cylinder(f'Cafe/Top_{i}',(x,y,1.06),.31,.035,'white')
    # Blue cable coils are prominent in all three real camera images.
    for i,(x,y,r) in enumerate([(-.20,1.12,.16),(1.14,1.58,.13)]):
        pts=[]
        for t in np.linspace(0,math.tau*3.1,220):
            radius=r+.005*t/math.tau + .012*math.sin(t*1.8+i) + .008*math.cos(t*2.3)
            pts.append((x+radius*math.cos(t),y+radius*.69*math.sin(t)+.008*math.cos(t*1.3),.009+.002*math.sin(t*2)))
        pts += [(x+.27,y-.09,.009),(x+.40,y-.13,.009)]
        room.cable(f'Clutter/BlueCoil_{i}',pts,.005,'blue')
        room.cable(f'Clutter/BlackTail_{i}',[(x+.39,y-.13,.009),(x+.57,y-.20,.009)],.006,'black')
    room.box('Clutter/Carton',(-2.08,2.67,.22),(.65,.45,.44),'cardboard',.006)
    room.box('Clutter/CartonTape',(-2.08,2.67,.444),(.07,.45,.003),'tape')
    # Left workstation and open metal shelving visible in the video sweep.
    room.box('Work/Desk',(-2.73,.66,.75),(.95,1.65,.04),'white',.007)
    for x in [-3.13,-2.33]:
        for y in [-.05,1.36]:
            room.box(f'Work/Leg_{x}_{y}',(x,y,.365),(.045,.045,.73),'frame')
    for i,y in enumerate([.13,.80]):
        room.box(f'Work/Monitor_{i}',(-2.76,y,1.12),(.055,.49,.29),'black',.008)
        room.box(f'Work/Stand_{i}',(-2.75,y,.85),(.035,.035,.17),'frame')
        room.box(f'Work/Foot_{i}',(-2.71,y,.785),(.21,.24,.015),'black')
    for x in [-3.23,-2.27]:
        for y in [1.70,2.22]:
            room.box(f'Rack/Post_{x}_{y}',(x,y,1.06),(.035,.035,2.12),'white')
    for k,z in enumerate([.12,.65,1.20,1.78,2.10]):
        room.box(f'Rack/Shelf_{k}',(-2.75,1.96,z),(1.02,.58,.03),'white')
        if k in [1,2,3]:
            for j in range(4):
                room.box(f'Rack/Bin_{k}_{j}',(-3.12+.25*j,1.95,z+.105),(.21,.35,.17),'blue',.009)
    # Tall window bench and plant silhouettes.
    room.box('WindowBench/Top',(3.05,.7,1.075),(.55,8.25,.045),'barwood',.008)
    for y in [-3.25,-1.9,.7,3.2,4.65]:
        room.box(f'WindowBench/Leg_{y}',(3.08,y,.51),(.045,.045,1.05),'frame')
    for i,y in enumerate([-.8,1.8,2.65]):
        room.cylinder(f'Plants/Pot_{i}',(3.04,y,1.18),.09,.20,'terracotta')
        for j in range(7):
            angle=j*math.tau/7
            tip=(3.04+.14*math.cos(angle),y+.12*math.sin(angle),1.36+.10*(j%3))
            room.cable(f'Plants/Stem_{i}_{j}',[(3.04,y,1.28),tip],.004,'leaf')
            # Thin folded leaf surfaces, rather than ellipsoids on sticks.
            axis=np.array([math.cos(angle),math.sin(angle),.35])
            across=np.array([-math.sin(angle),math.cos(angle),0])
            origin=np.array(tip)
            points=[]
            for t in np.linspace(0,1,7):
                width=.053*math.sin(math.pi*t)**.75
                center=origin+axis*(t-.5)*.16+np.array([0,0,.026*math.sin(math.pi*t)])
                for side in [-1,0,1]:
                    points.append(tuple(center+across*width*side+np.array([0,0,-.012*abs(side)*math.sin(math.pi*t)])))
            leaf=UsdGeom.Mesh.Define(stage,f'{ROOT}/Plants/Leaf_{i}_{j}')
            leaf.CreatePointsAttr(points)
            leaf.CreateFaceVertexCountsAttr([4]*12)
            leaf.CreateFaceVertexIndicesAttr([v for k in range(6) for m in range(2) for v in [k*3+m,(k+1)*3+m,(k+1)*3+m+1,k*3+m+1]])
            leaf.CreateSubdivisionSchemeAttr('catmullClark')
            leaf.CreateDoubleSidedAttr(True)
            room.bind(leaf.GetPrim(),'leaf')
    # Wooden bar stools with thin legs, footrests and a curved-back silhouette.
    for i,y in enumerate([-1.6,.9,3.25]):
        x=2.64
        room.box(f'Stools/Seat_{i}',(x,y,.75),(.36,.37,.045),'barwood',.035)
        room.box(f'Stools/Back_{i}',(x-.16,y,.99),(.035,.35,.17),'barwood',.016)
        for dx in [-.15,.15]:
            for dy in [-.16,.16]:
                room.cable(f'Stools/Leg_{i}_{dx}_{dy}',[(x+dx*1.35,y+dy*1.35,.03),(x+dx,y+dy,.74)],.010,'frame')
        for dy in [-.19,.19]:
            room.cable(f'Stools/Rung_{i}_{dy}',[(x-.18,y+dy,.28),(x+.18,y+dy,.28)],.007,'frame')
        room.cable(f'Stools/BackPost_{i}',[(x-.16,y-.15,.73),(x-.16,y-.15,1.03)],.009,'frame')
        room.cable(f'Stools/BackPostOther_{i}',[(x-.16,y+.15,.73),(x-.16,y+.15,1.03)],.009,'frame')
    # Long narrow shelf continues left of the cabinets on the front wall.
    room.box('FrontShelf/Top',(-2.74,4.64,1.25),(1.50,.30,.035),'barwood',.004)
    for x in [-3.40,-2.10]:
        room.box(f'FrontShelf/Leg_{x}',(x,4.64,.63),(.035,.035,1.23),'frame')
    # The empty tiled strip between the robot table and sofa is visible in
    # front_real.png. Translate background groups as a unit to keep that depth.
    for group in ['Storage', 'Sofa', 'Coffee', 'Cafe', 'Rack', 'Clutter']:
        UsdGeom.Xform.Define(stage, ROOT + '/' + group).AddTranslateOp().Set(Gf.Vec3d(0, 1.5, 0))
    dome=UsdLux.DomeLight.Define(stage,ROOT+'/Lights/Ambient')
    dome.CreateIntensityAttr(lighting['ambient_intensity'])
    dome.CreateColorAttr(Gf.Vec3f(.85,.90,1.0))
    metadata=dict(stage.GetRootLayer().customLayerData)
    metadata['referenceRoomRevision']=REVISION
    metadata['referenceRoomLighting']=json.dumps(lighting, sort_keys=True)
    metadata['referenceRoomNote']='Photo/video estimates; uncalibrated dimensions and photometry. No added collision geometry.'
    stage.GetRootLayer().customLayerData=metadata
