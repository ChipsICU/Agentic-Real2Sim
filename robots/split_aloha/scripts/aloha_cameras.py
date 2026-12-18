"""Three CAD-mounted Dabai DC1 rigs. No edits to the referenced Piper asset.

OpenCV coordinates: x right, y down, z forward. USD camera: x right,
y up, -z forward. UI extrinsic offsets use the USD camera frame.
"""
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom
from aloha_model import HERE, CONFIG, LIFT, CAD, PIPER, camera_mast_dimensions

NAMES=('camera_l','camera_f','camera_r')
COLORS={'camera_l':(1.,.34,.18,1.),'camera_f':(.12,.9,.42,1.),'camera_r':(.16,.55,1.,1.)}


def rig_paths(stage):
    paths={'camera_f':LIFT+'/CAD/Part_137/SensorRig'}
    for name,side in [('camera_l','LeftArm'),('camera_r','RightArm')]:
        root=stage.GetPrimAtPath(LIFT+'/'+side+'/Piper')
        link=next(p for p in Usd.PrimRange(root) if p.GetName()=='link6')
        paths[name]=str(link.GetPath())+'/PhotoAccessories/SensorRig'
    return paths


def camera_path(stage,name,stream='color'):
    return rig_paths(stage)[name]+'/Adjust/'+('Color' if stream=='color' else 'DepthFrame/Depth')


def xform(stage,path,position=(0,0,0),rotation=None):
    x=UsdGeom.Xform.Define(stage,path);x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float,position)))
    q=(rotation or Rotation.identity()).as_quat()
    x.AddOrientOp().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3]))))
    return x


def set_intrinsics(camera,stream,near,far):
    """USD pinhole plus native RTX OpenCV schema, retaining off-centre principal points."""
    w,h=stream['width'],stream['height'];fx,fy,cx,cy=stream['intrinsics']
    focal=10.;ha=focal*w/fx;va=focal*h/fy
    camera.CreateProjectionAttr('perspective');camera.CreateFocalLengthAttr(focal)
    camera.CreateHorizontalApertureAttr(ha);camera.CreateVerticalApertureAttr(va)
    # Gf/Usd frustum offsets: +x shifts the film right; +y shifts it upward.
    camera.CreateHorizontalApertureOffsetAttr((w/2-cx)*focal/fx)
    camera.CreateVerticalApertureOffsetAttr((cy-h/2)*focal/fy)
    camera.CreateClippingRangeAttr(Gf.Vec2f(float(near),float(far)))
    camera.CreateFocusDistanceAttr(1.);camera.CreateFStopAttr(0.)
    p=camera.GetPrim();assert p.ApplyAPI('OmniLensDistortionOpenCvPinholeAPI')
    p.GetAttribute('omni:lensdistortion:model').Set('opencvPinhole')
    prefix='omni:lensdistortion:opencvPinhole:'
    for key,value in zip(('fx','fy','cx','cy'),(fx,fy,cx,cy)):p.GetAttribute(prefix+key).Set(float(value))
    p.GetAttribute(prefix+'imageSize').Set(Gf.Vec2i(w,h))
    for key in ('k1','k2','p1','p2','k3','k4','k5','k6','s1','s2','s3','s4'):
        p.GetAttribute(prefix+key).Set(0.)
    p.CreateAttribute('sensor:resolution',Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(w,h))


def apply_camera(stage,name,settings,paths=None):
    validate_settings(settings)
    root=(paths or rig_paths(stage))[name]
    xform(stage,root+'/Adjust',settings['offset_m'],Rotation.from_euler('xyz',settings['rpy_deg'],degrees=True))
    xform(stage,root+'/Adjust/DepthFrame',settings['depth_offset_m'],Rotation.from_euler('xyz',settings['depth_rpy_deg'],degrees=True))
    for stream,suffix in [('color','/Adjust/Color'),('depth','/Adjust/DepthFrame/Depth')]:
        camera=UsdGeom.Camera.Define(stage,root+suffix)
        set_intrinsics(camera,settings[stream],settings['near_m'],settings['far_m'])
        camera.GetPrim().CreateAttribute('sensor:frequencyHz',Sdf.ValueTypeNames.Double).Set(float(settings['fps']))
        camera.GetPrim().SetCustomDataByKey('sensor',{'model':'Orbbec Dabai DC1','stream':stream,'intrinsicsSource':'User calibration','distortion':'Zero (not supplied)','depthExtrinsics':'User adjustable; initial depth and RGB frames coincide'})


def validate_settings(s):
    assert 0<s['near_m']<s['far_m'] and s['frustum_length_m']>0
    assert s['fps']==30,'The requested acquisition rate is 30 fps'
    for stream in ('color','depth'):
        v=s[stream];assert (v['width'],v['height'])==((640,480) if stream=='color' else (640,400))
        assert len(v['intrinsics'])==4 and np.isfinite(v['intrinsics']).all()
        assert min(v['intrinsics'][:2])>0
    for key in ('offset_m','rpy_deg','depth_offset_m','depth_rpy_deg'):
        assert len(s[key])==3 and np.isfinite(s[key]).all()


def build_cameras(stage):
    paths=rig_paths(stage)
    cm=json.loads((PIPER/'cad/manifest.json').read_text())
    R=np.array(cm['camera_to_tool_mm'])[:3,:3]
    lens=np.load(PIPER/'cad/DabaiDC1_05.npz')['vertices']
    wrist_origin=(lens.min(0)+lens.max(0))/2
    wrist_rotation=Rotation.from_matrix(R@np.diag([-1,1,-1]))
    _,_,front_origin=camera_mast_dimensions()
    # Part_137 already includes the user's 110 mm camera-height adjustment.
    front_rotation=Rotation.from_matrix(np.array([[0,0,-1],[-1,0,0],[0,1,0]]))
    for name in NAMES:
        xform(stage,paths[name],front_origin if name=='camera_f' else wrist_origin,
              front_rotation if name=='camera_f' else wrist_rotation)
        apply_camera(stage,name,CONFIG['cameras'][name],paths)


def frustum_local(stream,length):
    """Origin + four image-boundary rays at positive optical depth length."""
    w,h=stream['width'],stream['height'];fx,fy,cx,cy=stream['intrinsics']
    return np.array([[0,0,0]]+[[length*(u-cx)/fx,-length*(v-cy)/fy,-length]
                             for u,v in [(0,0),(w,0),(w,h),(0,h)]])


def read_intrinsics(camera):
    p=camera.GetPrim();pre='omni:lensdistortion:opencvPinhole:'
    return [float(p.GetAttribute(pre+k).Get()) for k in ('fx','fy','cx','cy')]


def verify_cameras(stage):
    report={};paths=rig_paths(stage)
    for name in NAMES:
        s=CONFIG['cameras'][name];row={'model':s['model'],'fps':s['fps'],'mount':s['mount']}
        for suffix,position,angles in [('/Adjust',s['offset_m'],s['rpy_deg']),
                                       ('/Adjust/DepthFrame',s['depth_offset_m'],s['depth_rpy_deg'])]:
            ops=UsdGeom.Xformable(stage.GetPrimAtPath(paths[name]+suffix)).GetOrderedXformOps()
            assert np.allclose(ops[0].Get(),position,atol=1e-8,rtol=0),(name,suffix,'translation')
            q=ops[1].Get()
            actual=Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).as_matrix()
            expected=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
            assert np.allclose(actual,expected,atol=1e-7,rtol=0),(name,suffix,'rotation')
        row['offset_m']=s['offset_m'];row['rpy_deg']=s['rpy_deg']
        for stream in ('color','depth'):
            c=UsdGeom.Camera.Get(stage,camera_path(stage,name,stream));assert c
            K=read_intrinsics(c);assert np.allclose(K,s[stream]['intrinsics'],atol=3e-5,rtol=0)
            assert list(c.GetPrim().GetAttribute('sensor:resolution').Get())==[s[stream]['width'],s[stream]['height']]
            assert c.GetPrim().GetAttribute('sensor:frequencyHz').Get()==30
            # Independently project Gf frustum corners back through the supplied K.
            gf=c.GetCamera(Usd.TimeCode.Default());window=gf.frustum.window
            corners=np.array([[window.min[0],window.max[1]],[window.max[0],window.max[1]],
                                                          [window.max[0],window.min[1]],[window.min[0],window.min[1]]])
            # Gf's perspective window is expressed at unit depth (not the clipping plane).
            uv=corners*np.array([K[0],-K[1]])+K[2:]
            expected=np.array([[0,0],[s[stream]['width'],0],[s[stream]['width'],s[stream]['height']],[0,s[stream]['height']]])
            err=float(abs(uv-expected).max());assert err<.001,(name,stream,uv,window)
            hfov=np.degrees(np.arctan(K[2]/K[0])+np.arctan((s[stream]['width']-K[2])/K[0]))
            vfov=np.degrees(np.arctan(K[3]/K[1])+np.arctan((s[stream]['height']-K[3])/K[1]))
            row[stream]={'resolution':[s[stream]['width'],s[stream]['height']],'intrinsics':K,'fov_deg':[float(hfov),float(vfov)],'frustum_projection_max_error_px':err}
        row['path']=paths[name];report[name]=row
    return report


class CameraStreams:
    """Six render products; only publish every 1/30 s of the supplied simulation clock."""
    def __init__(self,stage,settings=None):
        import omni.replicator.core as rep
        self.stage=stage;self.settings=copy.deepcopy(settings or CONFIG['cameras']);self.rep=rep
        self.products={};self.annotators={};self.latest={};self.sequence=0;self.last_time=-1.;self.timestamps=[]
        for name in NAMES:
            for stream in ('color','depth'):
                s=self.settings[name][stream];key=(name,stream)
                product=rep.create.render_product(camera_path(stage,name,stream),(s['width'],s['height']))
                ann=rep.AnnotatorRegistry.get_annotator('rgb' if stream=='color' else 'distance_to_image_plane')
                ann.attach(product);self.products[key]=product;self.annotators[key]=ann

    def sample(self,simulation_time,force=False):
        if not force and simulation_time-self.last_time<1/30-1e-8:return False
        data={}
        for key,ann in self.annotators.items():
            arr=np.asarray(ann.get_data());s=self.settings[key[0]][key[1]]
            if arr.shape[:2]!=(s['height'],s['width']):return False
            data[key]=arr.copy()
        self.latest=data;self.last_time=float(simulation_time);self.timestamps.append(self.last_time);self.sequence+=1
        return True

    def save_snapshot(self,directory,index=None):
        from PIL import Image
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        suffix=f'_{index:06d}' if index is not None else ''
        for (name,stream),arr in self.latest.items():
            if stream=='color':Image.fromarray(arr[:,:,:3]).save(directory/(name+suffix+'_color.png'))
            else:np.save(directory/(name+suffix+'_depth_m.npy'),arr.astype(np.float32))
        meta={'sequence':self.sequence,'simulation_time_s':self.last_time,'cameras':self.settings,'depth_units':'metres; z-depth (distance_to_image_plane); nonfinite pixels have no return',
              'world_from_usd_camera':{name:{stream:np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(camera_path(self.stage,name,stream)))).tolist() for stream in ('color','depth')} for name in NAMES}}
        (directory/('calibration'+suffix+'.json')).write_text(json.dumps(meta,indent=2)+'\n')

    def close(self):
        for key,ann in self.annotators.items():ann.detach(self.products[key])
        for product in self.products.values():product.destroy()
        self.annotators.clear();self.products.clear()
