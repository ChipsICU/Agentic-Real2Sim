"""Detail layer in the aligned building frame. Distances in metres."""
import math

import numpy as np
from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf


def finish(stage, path, name, color, metal=0., rough=.55):
    mat = UsdShade.Material.Define(stage, path + '/Looks/' + name)
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(rough)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metal)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def bind(obj, material):
    UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(material)


def box(stage, path, center, dims, material, yaw=0.):
    part = UsdGeom.Cube.Define(stage, path)
    part.CreateSizeAttr(1.)
    part.AddTranslateOp().Set(tuple(map(float, center)))
    if yaw:
        part.AddRotateZOp().Set(float(yaw))
    part.AddScaleOp().Set(dims)
    bind(part, material)
    return part


def corridor(stage, path):
    root = path + '/Passage'
    frame = UsdGeom.Xform.Define(stage, root)
    # The gap in the scan runs from u=10.68 to 12.06, with a partially open leaf.
    frame.AddTranslateOp().Set((11.37, 7.66 + .019*11.37, 0.))
    frame.AddRotateZOp().Set(math.degrees(.019))
    plaster = UsdShade.Material.Get(stage, path + '/_materials/Eggshell_plaster')
    metal = UsdShade.Material.Get(stage, path + '/_materials/Anodised_aluminium')
    jamb = finish(stage, path, 'Jamb', (.66,.63,.54))
    dim = finish(stage, path, 'Vestibule', (.13,.13,.125))
    dark = finish(stage, path, 'Sill', (.025,.024,.025), .12, .36)
    for i in (2, 3):
        stage.GetPrimAtPath(path + f'/Hall_partition_00{i}').SetActive(False)
    for j, (lo, hi) in enumerate([(-8.69, -.69), (.69, 4.54)]):
        mid = (lo+hi)/2
        box(stage, root+f'/Wall{j}', (mid,0.,1.44), (hi-lo,.13,2.88), plaster)
        box(stage, root+f'/Base{j}', (mid,0.,.058), (hi-lo,.157,.116), metal)
        side = 2*j-1
        box(stage, root+f'/Jamb{j}', (.687*side,0.,1.12), (.084,.2,2.24), jamb)
        box(stage, root+f'/Side{j}', (1.12*side,1.24,1.2), (.1,2.5,2.4), dim)
    box(stage, root+'/Lintel', (0.,0.,2.56), (1.38,.13,.64), plaster)
    box(stage, root+'/Header', (0.,0.,2.24), (1.47,.2,.08), jamb)
    box(stage, root+'/Threshold', (0.,-.05,.006), (1.38,.3,.014), dark)
    box(stage, root+'/Leaf', (-.578,.012,1.105), (.144,.05,2.20), jamb, 11)
    box(stage, root+'/RightLeaf', (.467,.012,1.105), (.378,.05,2.20), jamb, 1)
    box(stage, root+'/Hinge', (-.633,-.054,1.), (.02,.016,.09), metal)
    box(stage, root+'/InsideFloor', (0.,1.33,-.018), (2.3,2.48,.04), dim)
    box(stage, root+'/InsideCeiling', (0.,1.24,2.35), (2.3,2.5,.08), dim)
    box(stage, root+'/Back', (0.,2.49,1.2), (2.3,.12,2.4), dim)
    box(stage, root+'/BackDoor', (.23,2.4,1.07), (.91,.04,2.14), dark)
    box(stage, root+'/Handle', (.58,2.37,1.04), (.16,.045,.023), metal)
    light = UsdLux.RectLight.Define(stage, root+'/Spill')
    light.AddTranslateOp().Set((0.,1.19,2.29))
    light.CreateIntensityAttr(110.)
    light.CreateWidthAttr(.92)
    light.CreateHeightAttr(.64)
    # Horizontal safety rails and window sills at the two corridor ends.
    steel = finish(stage, path, 'Steel', (.54,.56,.6), .46, .23)
    for n, (u, v, sign) in enumerate([(-12.39,6.12,1), (24.,6.78,-1)]):
        rail = path + f'/Rail{n}'
        UsdGeom.Xform.Define(stage, rail)
        box(stage, rail+'/Sill', (u+.14*sign,v,.08), (.23,2.65,.16), dark)
        for j in range(5):
            box(stage, rail+f'/Bar{j}', (u+.235*sign,v,.246+.19*j),
                (.042,2.65,.023) if j < 4 else (.075,2.65,.062), steel)
        for j in range(4):
            box(stage, rail+f'/Post{j}', (u+.235*sign,v-.98+.65*j,.565), (.04,.04,.89), steel)


def cables(stage, path):
    blue = finish(stage, path, 'BlueCable', (.014,.049,.205), .06, .37)
    for i, (x,y,r) in enumerate([(3.61,-.265,.172),(3.58,-.962,.148),(.263,.402,.13)]):
        cord = UsdGeom.BasisCurves.Define(stage, path + f'/BlueCoil{i}')
        t = np.linspace(0, 6.3*math.pi, 180)
        radius = r + .006*t/math.pi + .009*np.sin(2.1*t+i)
        points = np.column_stack([x+.78*radius*np.cos(t), y+radius*np.sin(t),
                                  .009+.002*np.sin(2*t)+.0004*t]).tolist()
        if i == 2:
            points.extend([[.32,.29,.012],[.31,.22,.01],[.34,.205,.009],[.36,.28,.008]])
        else:
            points.extend([[x-.13,y+.24,.011],[x-.29,y+.35,.01]])
        cord.CreatePointsAttr(points)
        cord.CreateCurveVertexCountsAttr([len(points)])
        cord.CreateTypeAttr('linear')
        cord.CreateWidthsAttr([.012])
        cord.SetWidthsInterpolation('constant')
        bind(cord, blue)


def chair_details(stage, path, label, center, parts):
    # Orient each chair independently. The catalogue gives partial surface boxes.
    yaw = {32: 51., 33: 7., 34: -96., 35: -42., 36: 30.}[label]
    rot = Gf.Rotation(Gf.Vec3d.ZAxis(), yaw)
    origin = Gf.Vec3d(*center, 0.)
    padded = label in (34, 35)
    cushion = finish(stage, path, f'Fabric{label}', (.19,.18,.225) if padded else (.022,.022,.027))
    steel = UsdShade.Material.Get(stage, path + '/_materials/Brushed_nickel')
    rubber = UsdShade.Material.Get(stage, path + '/_materials/Lab___tire')
    for name, prim in parts:
        attr = prim.GetAttribute('xformOp:translate')
        attr.Set(origin + rot.TransformDir(attr.Get()-origin))
        angles = prim.GetAttribute('xformOp:rotateXYZ')
        angles.Set(angles.Get() + Gf.Vec3f(0., 0., yaw))
        if name in ('Seat', 'Backrest'):
            for child in prim.GetChildren():
                bind(UsdGeom.Mesh(child), cushion)
        if name == 'Foot':
            for child in prim.GetChildren():
                bind(UsdGeom.Mesh(child), steel)
    root = path + f'/Chair_{label}'
    frame = UsdGeom.Xform.Define(stage, root)
    frame.AddTranslateOp().Set(origin)
    frame.AddRotateZOp().Set(yaw)
    for i in range(5):
        angle = math.tau*i/5
        wheel = UsdGeom.Cylinder.Define(stage, root + f'/Wheel_{i}')
        wheel.CreateAxisAttr('Y')
        wheel.CreateHeightAttr(.052)
        wheel.CreateRadiusAttr(.035)
        wheel.AddTranslateOp().Set((.289*math.cos(angle), .289*math.sin(angle), .035))
        wheel.AddRotateZOp().Set(72.*i)
        bind(wheel, rubber)
    for i in (-1, 1):
        side = 'R' if i == 1 else 'L'
        box(stage, root+'/Support'+side, (.243*i,-.017,.535), (.033,.05,.238), rubber)
        box(stage, root+'/Arm'+side, (.243*i,.011,.665), (.055,.31,.029), rubber)
    for j in range(9):
        z = .55 + j*.055
        rib = box(stage, root+f'/Rib{j}', (0.,-.153-(z-.75)*.132,z), (.431,.012,.047), cushion)
        rib.AddRotateXOp().Set(7.56)
        offset, scale, tilt = rib.GetOrderedXformOps()
        rib.SetXformOpOrder([offset, tilt, scale])
