"""CAD Split Aloha assembly. References the preserved Piper without editing it."""
import hashlib, json, math, os, sys, xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

from paths import HERE, ASSETS, CONFIGS
CONFIG=json.loads((CONFIGS/'aloha_config.json').read_text())
PIPER=(HERE/CONFIG['piper_asset']).resolve().parent
from piper.geometry import Scene, quat
from piper import model as piper_model
import mujoco as mj
from aloha_appearance import HIDDEN, REVISION, cad_material, setup_materials, add_exterior

ROOT='/World/Robot'
BASE=ROOT+'/Base'
LIFT=ROOT+'/Lift'
SIDES=('LeftArm','RightArm')
CAD=json.loads((HERE/'assets/cad/manifest.json').read_text()) if (HERE/'assets/cad/manifest.json').exists() else None
GROUND=min(row['bounds_m'][0][2] for row in CAD['parts']) if CAD else 0

def piper_at(stage,side):
    old=piper_model.ROOT
    try:
        piper_model.ROOT=LIFT+'/'+side+'/Piper'
        return piper_model.Piper(stage)
    finally:piper_model.ROOT=old

def bounds(row):return np.array(row['bounds_m'])

def camera_mast_dimensions():
    rod=next(row for row in CAD['parts'] if row['instance']==90 and row['solid']==2)
    lens=next(row for row in CAD['parts'] if row['instance']==137 and row['solid']==5)
    bottom,top=bounds(rod)[:,2]
    center=bounds(lens).mean(0)
    return float(bottom),float(top),center

def camera_mast_vertices(vertices):
    """Lengthen only the straight span; retain section, drilled ends and normals."""
    bottom,top,_=camera_mast_dimensions()
    result=vertices.copy()
    # No feature vertices occur at this cut between the two drilled ends.
    upper=result[:,2]>(bottom+top)/2
    result[upper,2]+=CONFIG['camera_mast']['length_m']-(top-bottom)
    return result

def position_mast_camera(stage):
    bottom,_,center=camera_mast_dimensions()
    dz=bottom+CONFIG['camera_mast']['optical_center_above_bottom_m']-center[2]
    for i in (85,86,137):
        x=UsdGeom.Xform.Define(stage,LIFT+f'/CAD/Part_{i:03d}')
        x.AddTranslateOp(opSuffix='cameraHeight').Set(Gf.Vec3d(0,0,float(dz)))

def material_for(row):
    i,j=row['instance'],row['solid'];b=bounds(row);center=b.mean(0);size=b[1]-b[0]
    if 18<=i<=49 or 52<=i<=83:return 'Chain'
    if i==0:
        # CAD colours are applied when present; rubber tyres classified by their low height.
        if center[2]<.16 and size[2]>.12:return 'Rubber'
        if row.get('cad_color'):
            c=np.array(row['cad_color'])
            if c.mean()<.22:return 'Black'
            if c[0]>.5 and c[1]<.3:return 'Red'
        return 'Shell'
    if i in (15,85,86,87,100):
        return 'Steel' if i==15 and (9<=j<=16 or 20<=j<=23) else 'Black'
    if i==8:return 'Black' if j in (6,7,10,11) else 'Aluminium'
    if i==90:return 'Aluminium'
    if i in (97,98,99,101,129):return 'Black'
    if i in (1,3,5,137):
        if i in (5,137) and j in (4,5,6,7):return 'Optics'
        if i==1:return 'Lidar'
        return 'Black' if j<4 else 'Aluminium'
    if i in (4,13,16,84):return 'Black'
    if i in (6,7,10,11,12,14,17,89):return 'Shell' if i in (6,10,89) else 'Steel'
    return 'Shell'

def materials(scene):
    for name,col,rough,metal in [
      ('Shell',(.72,.735,.71),.31,.12),('Aluminium',(.53,.56,.57),.28,.78),
      ('Black',(.018,.021,.024),.34,.35),('Chain',(.026,.03,.033),.56,.03),
      ('Rubber',(.018,.021,.022),.77,0),('Steel',(.44,.47,.49),.24,.85),
      ('Red',(.42,.015,.012),.32,.1),('Optics',(.013,.028,.042),.12,.5),
      ('Lidar',(.055,.064,.068),.22,.55),('LabelWhite',(.80,.81,.78),.62,0)]:
        scene.material(name,col,rough,metal)


def make_xform(stage,path,position=None,rotation=None):
    x=UsdGeom.Xform.Define(stage,path);x.ClearXformOpOrder()
    if position is not None:x.AddTranslateOp().Set(Gf.Vec3d(*map(float,position)))
    if rotation is not None:x.AddOrientOp().Set(quat(rotation))
    return x


@lru_cache(maxsize=1024)
def chain_frames(lift):
    """Two rigid-link drag chains with fixed lower ends and translating moving ends."""
    inspect=json.loads((HERE/'assets/cad/assembly_inspection.json').read_text())
    R=np.array(CAD['cad_to_robot_rotation']);origin=np.array(CAD['cad_origin_mm'])
    results={}
    for first,last in ((18,49),(52,83)):
        centers=[]
        for i in range(first,last+1):
            center=np.array(inspect[i]['bounds_mm']).reshape(2,3).mean(0)
            centers.append(R@(center-origin)/1000)
        centers=np.array(centers);distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(centers,axis=0),axis=1))]
        radius=(centers[0,0]-centers[-1,0])/2
        moving=centers[0].copy();moving[2]+=lift;fixed=centers[-1]
        arc_z=(distance[-1]+moving[2]+fixed[2]-np.pi*radius)/2
        up_len=arc_z-moving[2]
        desired=[];tangents=[]
        for s in distance:
            if s<up_len:p=moving+[0,0,s];t=np.array([0.,0,1])
            elif s<up_len+np.pi*radius:
                theta=(s-up_len)/radius
                p=np.array([moving[0]-radius+radius*np.cos(theta),moving[1],arc_z+radius*np.sin(theta)])
                t=np.array([-np.sin(theta),0,np.cos(theta)])
            else:p=np.array([fixed[0],fixed[1],arc_z-(s-up_len-np.pi*radius)]);t=np.array([0.,0,-1])
            desired.append(p);tangents.append(t)
        native=np.gradient(centers,axis=0);native/=np.linalg.norm(native,axis=1)[:,None]
        for k,i in enumerate(range(first,last+1)):
            a,b=native[k],tangents[k];axis=np.cross(a,b);cos=np.clip(a@b,-1,1)
            rot=Rotation.identity() if np.linalg.norm(axis)<1e-8 else Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.arccos(cos))
            results[i]=(desired[k]-rot.apply(centers[k]),rot)
    return results


def set_lift(stage,value,time=Usd.TimeCode.Default()):
    lo,hi=CONFIG['lift_range_m'];value=float(np.clip(value,lo,hi))
    stage.GetPrimAtPath(LIFT).GetAttribute('xformOp:translate:lift').Set(Gf.Vec3d(0,0,value),time)
    update_chains(stage,value,time)


def update_chains(stage,value,time=Usd.TimeCode.Default()):
    for i,(pos,rot) in chain_frames(value).items():
        path=BASE+f'/DragChains/Link_{i:03d}'
        stage.GetPrimAtPath(path).GetAttribute('xformOp:translate').Set(Gf.Vec3d(*map(float,pos)),time)
        stage.GetPrimAtPath(path).GetAttribute('xformOp:orient').Set(quat(rot),time)


def add_labels(scene):
    """Apply the final extracted label textures without requiring source photos."""
    scene.material('ColumnBrand',(.6,.6,.6),.38,.55,'./surfaces/column_brand.png')
    surface=UsdShade.Shader.Get(scene.s,'/World/Materials/ColumnBrand/Surface')
    texture=UsdShade.Shader.Get(scene.s,'/World/Materials/ColumnBrand/Image')
    surface.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(),'a')
    surface.CreateInput('opacityThreshold',Sdf.ValueTypeNames.Float).Set(.05)
    x=.22265;z=1.445
    scene.mesh(BASE+'/ColumnBrand',[[x,-.024,z-.105],[x,.024,z-.105],[x,.024,z+.105],[x,-.024,z+.105]],[[0,1,2,3]],'ColumnBrand',uv=[[0,0],[1,0],[1,1],[0,1]])
    # Product/serial and QC stickers on the existing top cap, no cap geometry change.
    for name,file in [('ColumnProduct','column_product.png'),('ColumnQC','column_qc.png')]:
        scene.material(name,(.8,.8,.8),.65,0,'./surfaces/'+file)
    sh=UsdShade.Shader.Get(scene.s,'/World/Materials/ColumnQC/Surface');tex=UsdShade.Shader.Get(scene.s,'/World/Materials/ColumnQC/Image')
    sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'a');sh.CreateInput('opacityThreshold',Sdf.ValueTypeNames.Float).Set(.05)
    z=1.61248
    scene.mesh(BASE+'/ColumnProduct',[[.151,-.048,z],[.151,.048,z],[.203,.048,z],[.203,-.048,z]],[[3,2,1,0]],'ColumnProduct',uv=[[1,0],[0,0],[0,1],[1,1]])
    scene.mesh(BASE+'/ColumnQC',[[.190,.059,z],[.190,.074,z],[.205,.074,z],[.205,.059,z]],[[3,2,1,0]],'ColumnQC',uv=[[1,0],[0,0],[0,1],[1,1]])
    # Side manufacturer plates as visible in the scan.
    scene.material('AgilePlate',(.1,.1,.1),.45,.3,'./surfaces/agile_plate.png')
    for side in (-1,1):
        y=side*.2518
        scene.mesh(BASE+f'/Exterior/AgilePlate_{side+1}',[[-.314,y,.286],[-.185,y,.286],[-.185,y,.325],[-.314,y,.325]],[[0,1,2,3]] if side<0 else [[3,2,1,0]],'AgilePlate',uv=([[0,0],[1,0],[1,1],[0,1]] if side<0 else [[1,0],[0,0],[0,1],[1,1]]))



def add_feeds(scene):
    from scipy.interpolate import CubicSpline
    for side,center in zip(SIDES,CAD['arm_base_centers_m']):
        sign=1 if side=='LeftArm' else -1
        end=np.array(center)+[-.077,0,.035]
        points=np.array([[.2178,sign*.1223,1.5124],[.228,sign*.135,1.57],
                         [.245,sign*.19,1.67],[.270,sign*.265,1.69],end])
        samples=CubicSpline(np.arange(len(points)),points,bc_type='natural')(np.linspace(0,len(points)-1,100))
        scene.wire(LIFT+'/CableFeeds/'+side,samples,.002,'Chain')


def build_asset():
    global CAD,GROUND
    CAD=json.loads((HERE/'assets/cad/manifest.json').read_text())
    GROUND=min(row['bounds_m'][0][2] for row in CAD['parts'])
    stage=Usd.Stage.CreateNew(str(ASSETS/'SplitAloha.usdc'));scene=Scene(stage)
    world=scene.group('/World');stage.SetDefaultPrim(world.GetPrim());UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
    scene.group(ROOT,[0,0,-GROUND]);scene.group(BASE);scene.group(LIFT).AddTranslateOp(opSuffix='lift').Set(Gf.Vec3d(0,0,CONFIG['lift_m']))
    materials(scene);setup_materials(scene)
    chain=set(range(18,50))|set(range(52,84));created=set()
    for row in CAD['parts']:
        i=row['instance'];group=LIFT if row['group']=='lift' or (i==8 and row['solid']==11) else BASE
        if i in chain:
            parent=BASE+f'/DragChains/Link_{i:03d}'
            if i not in created:make_xform(stage,parent,[0,0,0],Rotation.identity());created.add(i)
        else:parent=group+f'/CAD/Part_{i:03d}'
        data=np.load(HERE/'assets/cad'/row['mesh'])
        vertices=camera_mast_vertices(data['vertices']) if (i,row['solid'])==(90,2) else data['vertices']
        mesh=scene.mesh(parent+f'/Solid_{row["solid"]:03d}',vertices,data['faces'],cad_material(row,material_for(row)),data['normals'])
        if (i,row['solid']) in HIDDEN:mesh.CreateVisibilityAttr('invisible')
        mesh.GetPrim().SetCustomDataByKey('cad',{'instance':i,'solid':row['solid'],'part':row['name']})
    position_mast_camera(stage)
    for side,center in zip(SIDES,CAD['arm_base_centers_m']):
        arm=scene.group(LIFT+'/'+side,center)
        arm.GetPrim().GetReferences().AddReference(os.path.relpath(PIPER/'Piper.usdc',ASSETS))
        arm.GetPrim().SetCustomDataByKey('sourceSHA256',hashlib.sha256((PIPER/'Piper.usdc').read_bytes()).hexdigest())
        piper_at(stage,side).set_pose(CONFIG['arm_pose_deg'],CONFIG['jaw_half_travel_m'])
    add_exterior(scene,BASE);add_labels(scene);add_feeds(scene)
    from aloha_cameras import build_cameras
    build_cameras(stage)
    set_lift(stage,CONFIG['lift_m'])
    stage.GetPrimAtPath(ROOT).SetCustomDataByKey('modeling',{'geometry':'STEP follower assembly + preserved Piper references','motion':'Kinematic asset; separate Physics scene supplies PhysX','units':'metres','forward':'+X','left':'+Y','up':'+Z'})
    stage.GetRootLayer().Save()
    return stage
