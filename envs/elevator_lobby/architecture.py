"""Metric elevator hall fitted to DISCOVERSE's orthographic Gaussian projections."""
from pxr import UsdGeom, UsdShade, UsdPhysics, Sdf
import numpy as np

from .scene import _material, _mesh


# Local u follows the long wall. Positive v points from the lab to the elevators.
T = np.array([-.552704, .833370, 0.])
N = np.array([.833370, .552704, 0.])
Z = np.array([0., 0., 1.])
LOW, HIGH = -4.67, 5.79
LAB, BANK = -1.956, 1.926
HEIGHT = 3.4


def architecture(stage):
    root = '/World/Hall/'
    UsdGeom.Xform.Define(stage, '/World/Hall')
    for i in range(4):
        light = stage.GetPrimAtPath(f'/World/CeilingLight_{i}')
        light.GetAttribute('inputs:intensity').Set(3950.)
        light.GetAttribute('inputs:color').Set((.77,.96,1.))
    # Preserve the diffuse component of the captured lighting even under deep jambs.
    def captured(name, gain=(.508, .61, .645), image=None):
        mat = _material(stage, name, gain, image or name+'.jpg')
        surf = UsdShade.Shader.Get(stage, str(mat.GetPath())+'/Surface')
        tex = UsdShade.Shader.Get(stage, str(mat.GetPath())+'/Texture')
        surf.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), 'rgb')
        return mat
    surfaces = {key: captured(key) for key in ['bank','ceiling','directory','south','north']}
    # The ortho floor already includes the pools of ceiling illumination.
    surfaces['floor'] = captured('floor', (.453, .546, .579))
    surfaces['threshold'] = captured('threshold', (1.87, 1.96, 2.04), 'floor.jpg')

    def panel(name, points, texture):
        # The UV maps use the original six orthographic camera frames (metres).
        p = np.asarray(points)
        u, v, z = p.T
        coords = {
            'directory': ((u+5)/12, z/HEIGHT), 'bank': ((7-u)/12, z/HEIGHT),
            'floor': ((u+5)/12, (2-v)/4), 'ceiling': ((u+5)/12, (2+v)/4),
            'south': ((2-v)/4, z/HEIGHT), 'north': ((2+v)/4, z/HEIGHT),
        }
        uv = np.column_stack(coords[texture])
        if name.endswith('Sill'):
            # Sample the same granite border as the landing, avoiding the
            # occluded outer strip at the very edge of the scan.
            uv = np.column_stack(((u+5)/12, .033 + (v-BANK)*.142))
            texture = 'threshold'
        if name.endswith('Reveal') or name.endswith('Header'):
            uv = np.column_stack((.178+(v-BANK)*.023, .08+.26*z+.12*(u-u[0])))
            texture = 'bank'
        obj = _mesh(stage, root + name, (p @ [T, N, Z]).astype('f'), [[0, 1, 2, 3]], uv)
        mat = surfaces[texture]
        UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat)
        if name != 'Floor':
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim())

    def bank(name, a, b, bottom=0., top=HEIGHT, v=BANK):
        panel(name, [(a,v,bottom), (a,v,top), (b,v,top), (b,v,bottom)], 'bank')

    panel('Floor', [(LOW,LAB,0), (LOW,BANK,0), (HIGH,BANK,0), (HIGH,LAB,0)], 'floor')
    panel('Ceiling', [(LOW,LAB,HEIGHT), (HIGH,LAB,HEIGHT), (HIGH,BANK,HEIGHT), (LOW,BANK,HEIGHT)], 'ceiling')
    panel('Lab', [(LOW,LAB,0), (HIGH,LAB,0), (HIGH,LAB,HEIGHT), (LOW,LAB,HEIGHT)], 'directory')
    for u, name in ((LOW,'south'), (HIGH,'north')):
        wall = [(u,LAB,0), (u,LAB,HEIGHT), (u,BANK,HEIGHT), (u,BANK,0)]
        panel(name, wall if u == LOW else wall[::-1], name)
    cabinet = UsdGeom.Xform.Define(stage, root+'Hydrant')
    cabinet.AddTranslateOp().Set(tuple(T*(-3.93) + N*1.815))
    cabinet.AddRotateZOp().Set(float(np.degrees(np.arctan2(T[1], T[0]))))
    shell = UsdGeom.Cube.Define(stage, root+'Hydrant/Box')
    shell.CreateSizeAttr(1.)
    shell.AddTranslateOp().Set((0.,0.,1.098))
    shell.AddScaleOp().Set((.805,.209,1.89))
    UsdPhysics.CollisionAPI.Apply(shell.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(shell.GetPrim()).Bind(_material(stage,'Steel',(.16,.365,.46)))
    panel_mesh = _mesh(stage,root+'Hydrant/Front',
                       [(.403,.106,.153),(.403,.106,2.043),(-.403,.106,2.043),(-.403,.106,.153)],
                       [[0,1,2,3]],[(0,0),(0,1),(1,1),(1,0)])
    UsdShade.MaterialBindingAPI.Apply(panel_mesh.GetPrim()).Bind(captured('cabinet'))
    red = _material(stage, 'RedPipe', (.115,.011,.012))
    for j,(u,v) in enumerate([(5.64,-1.84),(-4.53,1.812),(-4.53,-1.84)]):
        pipe = UsdGeom.Cylinder.Define(stage,root+f'Riser_{j}')
        pipe.CreateRadiusAttr(.057)
        pipe.CreateHeightAttr(HEIGHT)
        pipe.AddTranslateOp().Set(tuple(T*u+N*v+Z*HEIGHT/2))
        UsdShade.MaterialBindingAPI.Apply(pipe.GetPrim()).Bind(red)
    start = LOW
    for i, center in enumerate((-1.825, 1.145, 4.185)):
        left, right = center-.595, center+.595
        edge = 2.28
        depth = 2.35
        name = f'Lift_{i+1}/'
        UsdGeom.Xform.Define(stage, root + name.rstrip("/"))
        bank(f'Wall_{i}', start, left)
        bank(name+'Lintel', left, right, edge)
        for side, u in (('Left', left), ('Right', right)):
            panel(name+side+'Reveal', [(u,BANK,0), (u,depth,0), (u,depth,edge), (u,BANK,edge)], 'bank')
        for key, z in (('Sill', 0.), ('Header', edge)):
            panel(name+key, [(left,BANK,z), (right,BANK,z), (right,depth,z), (left,depth,z)], 'bank')
        bank(name+'LeftDoor', left, center, 0., edge, depth)
        bank(name+'RightDoor', center, right, 0., edge, depth)
        start = right
    bank('Wall_3', start, HIGH)
    for index, (u, v) in enumerate([(-.06, 1.68), (2.635, 1.69)]):
        waste_bin(stage, root + f'Bin_{index+1}', u, v, index == 0)


def waste_bin(stage, path, u, v, occupied):
    """Fit the two rectangular receptacles to the scan, in metres."""
    frame = UsdGeom.Xform.Define(stage, path)
    frame.AddTranslateOp().Set(tuple(T*u + N*v))
    frame.AddRotateZOp().Set(float(np.degrees(np.arctan2(T[1], T[0]))))
    brass = _material(stage, 'Brass', (.25, .18, .057))
    shader = UsdShade.Shader.Get(stage, str(brass.GetPath()) + '/Surface')
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(.55)
    shader.GetInput('roughness').Set(.4)
    black = _material(stage, 'BlackLiner', (.007, .009, .012))
    stone = _material(stage, 'Onyx', (1.6, 1.6, 1.6), 'onyx.jpg')

    def box(name, xyz, size, mat):
        cube = UsdGeom.Cube.Define(stage, path + '/' + name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(xyz)
        cube.AddScaleOp().Set(size)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        return cube

    body = box('Body', (0., 0., .296), (.273, .273, .592), brass)
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    for i in range(4):
        # Local +Y points towards the corridor.
        panel = _mesh(stage, path + f'/Inset_{i}',
                      [(-.094,.137,.046),(-.094,.137,.53),(.094,.137,.53),(.094,.137,.046)],
                      [[0,1,2,3]], [(0,0),(0,1),(1,1),(1,0)])
        panel.AddRotateZOp().Set(90*i)
        UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(stone)
        for name, y, z, w, d, h, mat in [
                ('Lip', .139, .59, .294, .016, .054, brass),
                ('Trim', .144, .562, .303, .016, .009, brass),
                ('Rim', .143, .642, .312, .026, .05, black)]:
            part = UsdGeom.Cube.Define(stage, path + '/' + name + str(i))
            part.CreateSizeAttr(1.)
            part.AddRotateZOp().Set(90*i)
            part.AddTranslateOp().Set((0., y, z))
            part.AddScaleOp().Set((w, d, h))
            UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)
    for i, (x,y) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
        box(f'Corner_{i}', (.132*x,.132*y,.284), (.021,.021,.568), brass)
    box('Plinth', (0.,0.,.011), (.284,.284,.022), brass)
    box('Opening', (0.,0.,.595), (.264,.264,.006), black)
    box('Tray', (.068,0.,.621), (.119,.25,.045), brass)
    box('Sand', (.068,0.,.644), (.094,.226,.003), _material(stage,'Sand',(.45,.42,.32)))
    if occupied:
        packet = box('Packet', (-.068,.045,.704), (.122,.054,.212), black)
        rotate = packet.AddRotateXYZOp()
        rotate.Set((-19.,-30.,-12.))
        offset, scale, _ = packet.GetOrderedXformOps()
        packet.SetXformOpOrder([offset, rotate, scale])
        ink = _material(stage, 'Print', (.055,.073,.074))
        for j in range(3):
            for k in range(2):
                dot = UsdGeom.Cylinder.Define(stage, path + f'/Print_{j}_{k}')
                dot.CreateRadiusAttr(.016)
                dot.CreateHeightAttr(.001)
                dot.CreateAxisAttr('Y')
                dot.AddTranslateOp().Set((-.068,.045,.704))
                dot.AddRotateXYZOp().Set(rotate.Get())
                dot.AddTranslateOp(opSuffix='local').Set((-.028 + .056*k,.027,-.045 + .056*j))
                UsdShade.MaterialBindingAPI.Apply(dot.GetPrim()).Bind(ink)
