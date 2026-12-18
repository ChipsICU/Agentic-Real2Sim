"""Build, inspect, render and simulate the photo-matched Split Aloha in Isaac 6.2."""
import argparse,json,sys,math
from pathlib import Path
from paths import HERE, ASSETS, CONFIGS, OUTPUT
p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['build','view','render','verify','simulate','capture'],nargs='?',default='view')
p.add_argument('--headless',action='store_true');p.add_argument('--demo',action='store_true');p.add_argument('--physics',action='store_true');p.add_argument('--path-tracing',action='store_true');p.add_argument('--frames',type=int,default=0);p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=1024);p.add_argument('--rebuild',action='store_true')
p.add_argument('--views',nargs='+',choices=['ThreeQuarter','Front','Rear','Side','LiftDetail','ColumnLabel','TopLabel','RearDetail','BaseDetail'],help='Render only these named cameras')
p.add_argument('--output-dir',type=Path,help='Directory for 30 fps RGB/depth capture sequences')
p.add_argument('--camera-ui-test',action='store_true',help='Exercise camera UI controls and persistence before capturing')
a=p.parse_args()
sys.path.insert(0, str(HERE.parents[1]))
from envs.common.rendering import configure_rendering, capture_state
from isaacsim import SimulationApp
app=SimulationApp({'headless':a.headless or (a.command!='view' and not a.camera_ui_test),'renderer':'PathTracing' if a.path_tracing else 'RayTracedLighting','width':a.width,'height':a.height,'window_width':1920,'window_height':1080,'multi_gpu':False,'sync_loads':True,'extra_args':['--/app/asyncRendering=false','--/rtx-transient/dlssg/enabled=false']})
import numpy as np
import carb,omni.usd,omni.timeline
from pxr import Gf,Usd,UsdGeom,UsdPhysics,UsdUtils
from aloha_model import HERE,CONFIG,CAD,ROOT,BASE,LIFT,SIDES,PIPER,GROUND,build_asset,piper_at,set_lift,update_chains,material_for,camera_mast_vertices
from aloha_scene import build_preview,VIEWS

def build():
 build_asset()
 from aloha_physics import build_physics
 build_physics();build_preview();build_preview(True)
 print('BUILT SplitAloha visual and PhysX assets',flush=True)

def verify():
 import hashlib,xml.etree.ElementTree as ET
 preserved=json.loads((CONFIGS/'piper_preserved.json').read_text())
 changed=[name for name,h in preserved.items() if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h]
 assert not changed,('Bundled Piper resource changed',changed)
 upstream=ET.parse(HERE/'assets/upstream/robot.urdf').getroot()
 lift_limit=upstream.find("joint[@name='lifting_joint']/limit")
 assert CONFIG['lift_range_m']==[float(lift_limit.get('lower')),float(lift_limit.get('upper'))]
 mount_origins=[np.fromstring(upstream.find(f"joint[@name='arm_and_lifting_{side}']/origin").get('xyz'),sep=' ') for side in ('left','right')]
 assert abs(np.linalg.norm(mount_origins[0]-mount_origins[1])-.612)<1e-6
 upstream_manifest=json.loads((HERE/'assets/upstream/manifest.json').read_text())
 for item in upstream_manifest['files']:
  assert hashlib.sha256((HERE/item['path']).read_bytes()).hexdigest()==item['sha256']
 stage=Usd.Stage.Open(str(ASSETS/'SplitAloha.usdc'));assert stage.GetDefaultPrim().GetPath()=='/World'
 from aloha_cameras import verify_cameras
 camera_report=verify_cameras(stage)
 for side in SIDES:
  arm=piper_at(stage,side)
  for attr in arm.ops.values():
   assert np.max(np.abs(np.asarray(attr.Get())))<1e-8,('Nonzero initial joint',str(attr.GetPath()))
 for filename in ('SplitAloha.usdc','SplitAlohaPhysics.usdc','SplitAlohaPreview.usda','SplitAlohaSim.usda'):
  _,_,missing=UsdUtils.ComputeAllDependencies(str(ASSETS/filename));assert not missing,(filename,missing)
 cache=UsdGeom.XformCache();centers=[]
 for side in SIDES:
  path=LIFT+'/'+side+'/Piper/base_link';centers.append(np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation()))
 assert abs(np.linalg.norm(centers[0]-centers[1])-.612)<1e-6
 for row in CAD['parts']:
  i=row['instance'];parent=BASE+f'/DragChains/Link_{i:03d}' if 18<=i<=49 or 52<=i<=83 else (LIFT if row['group']=='lift' or (i==8 and row['solid']==11) else BASE)+f'/CAD/Part_{i:03d}'
  mesh=UsdGeom.Mesh.Get(stage,parent+f'/Solid_{row["solid"]:03d}');assert mesh,row
  source=np.load(HERE/'assets/cad'/row['mesh'])
  expected=camera_mast_vertices(source['vertices']) if (i,row['solid'])==(90,2) else source['vertices']
  assert np.array_equal(np.array(mesh.GetPointsAttr().Get()),expected)
 from aloha_appearance import HIDDEN, REVISION
 for i,j in HIDDEN:
  assert UsdGeom.Imageable(stage.GetPrimAtPath((LIFT if i==90 else BASE)+f'/CAD/Part_{i:03d}/Solid_{j:03d}')).ComputeVisibility()=='invisible'
 # Wheel geometry and materials must match the original delivery exactly.
 for j in (77,140,222,245,101,121,164,165,171,178,241,6):
  path=BASE+f'/CAD/Part_000/Solid_{j:03d}'
  current=stage.GetPrimAtPath(path)
  source_row=next(row for row in CAD['parts'] if row['instance']==0 and row['solid']==j)
  assert list(map(str,current.GetRelationship('material:binding').GetTargets()))==['/World/Materials/'+material_for(source_row)],path
 assert not any(p.GetName().startswith(('Hub_','HubAxle_','HubBolt_')) for p in stage.Traverse())
 brand=np.array(UsdGeom.Mesh.Get(stage,BASE+'/ColumnBrand').GetPointsAttr().Get())
 assert np.all(brand[:,0]>.2225),'Column label must be on +X front face'
 for name in ('ColumnBrand','ColumnProduct','ColumnQC'):
  assert stage.GetPrimAtPath(BASE+'/'+name),name
 # Measure the authored rod and lens in world coordinates, independent of build formulas.
 rod=UsdGeom.Mesh.Get(stage,LIFT+'/CAD/Part_090/Solid_002')
 lens=UsdGeom.Mesh.Get(stage,LIFT+'/CAD/Part_137/Solid_005')
 def world_points(mesh):
  tr=UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
  return np.array([tr.Transform(Gf.Vec3d(*map(float,p))) for p in mesh.GetPointsAttr().Get()])
 rp=world_points(rod);lp=world_points(lens)
 rod_length=float(np.ptp(rp[:,2]));camera_height=float((lp[:,2].min()+lp[:,2].max())/2-rp[:,2].min())
 assert abs(rod_length-CONFIG['camera_mast']['length_m'])<1e-6
 assert abs(camera_height-CONFIG['camera_mast']['optical_center_above_bottom_m'])<1e-6
 assert stage.GetPrimAtPath(LIFT).GetAttribute('xformOp:translate:lift').Get()[2]==CONFIG['lift_m']
 # Translation of each arm mount must equal the commanded lift over its whole range.
 mounts=[]
 with Usd.EditContext(stage,stage.GetSessionLayer()):
  for lift in (-.6,-.55,-.3,0):
   set_lift(stage,lift);cache=UsdGeom.XformCache()
   for side,center in zip(SIDES,CAD['arm_base_centers_m']):
    actual=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LIFT+'/'+side+'/Piper/base_link')).ExtractTranslation())
    assert np.max(abs(actual-(np.array(center)+[0,0,lift-GROUND])))<1e-6
   mounts.append(lift)
  arms=[piper_at(stage,side) for side in SIDES];max_fk=0
  for t in (0,2,4,6,8):
   q,jaw,lift=demo(t);set_lift(stage,lift)
   for arm,center in zip(arms,CAD['arm_base_centers_m']):
    arm.set_pose(q,jaw);cache=UsdGeom.XformCache()
    for body,path in arm.named_paths.items():
     actual=np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)).ExtractTranslation())
     expected=arm.data.body(body).xpos+np.array(center)+[0,0,lift-GROUND]
     e=np.linalg.norm(actual-expected);max_fk=max(max_fk,float(e));assert e<2e-6,(path,e)
  set_lift(stage,CONFIG['lift_m'])
  for arm in arms:arm.set_pose(CONFIG['arm_pose_deg'],CONFIG['jaw_half_travel_m'])
 # Match the actual Piper mounting bores and underside to the CAD support sheet.
 bolt_centers=np.array([np.array(row['bounds_m']).mean(0)[:2] for row in CAD['parts'] if row['instance']==15 and 9<=row['solid']<=16])
 max_bore=0;max_sole=0;cache=UsdGeom.XformCache()
 for side,center in zip(SIDES,CAD['arm_base_centers_m']):
  for x in (-.04,.03):
   for y in (-.035,.035):
    e=np.linalg.norm(bolt_centers-(np.array(center[:2])+[x,y]),axis=1).min();max_bore=max(max_bore,float(e));assert e<1e-6
  mesh=UsdGeom.Mesh.Get(stage,LIFT+'/'+side+'/Piper/base_link/Geom_0');tr=cache.GetLocalToWorldTransform(mesh.GetPrim())
  bottom=min(tr.Transform(Gf.Vec3d(*p))[2] for p in mesh.GetPointsAttr().Get())
  support=max(np.load(HERE/'assets/cad/part_015_008.npz')['vertices'][:,2])+CONFIG['lift_m']-GROUND
  e=abs(bottom-support);max_sole=max(max_sole,float(e));assert e<1e-6
 # Check physical joint anchors and source DOF count before runtime verification.
 physical=Usd.Stage.Open(str(ASSETS/'SplitAlohaPhysics.usdc'));cache=UsdGeom.XformCache();max_anchor=0
 assert abs(physical.GetPrimAtPath(ROOT+'/Joints/lifting_joint').GetAttribute('drive:linear:physics:targetPosition').Get()-CONFIG['lift_m'])<1e-6
 for prim in physical.Traverse():
  if not prim.IsA(UsdPhysics.Joint):continue
  j=UsdPhysics.Joint(prim);p0=j.GetLocalPos0Attr().Get();p1=j.GetLocalPos1Attr().Get();b0=j.GetBody0Rel().GetTargets();b1=j.GetBody1Rel().GetTargets()
  if prim.GetName()=='lifting_joint':continue
  t0=cache.GetLocalToWorldTransform(physical.GetPrimAtPath(b0[0])) if b0 else Gf.Matrix4d(1)
  t1=cache.GetLocalToWorldTransform(physical.GetPrimAtPath(b1[0]))
  e=np.linalg.norm(np.array(t0.Transform(Gf.Vec3d(p0)))-np.array(t1.Transform(Gf.Vec3d(p1))))
  if prim.IsA(UsdPhysics.PrismaticJoint):continue
  max_anchor=max(max_anchor,float(e));assert e<2e-6,(str(prim.GetPath()),e)
 report=dict(explicit_visibility_exceptions=[LIFT+'/CAD/Part_090/Solid_001'],explicit_geometry_exceptions=[LIFT+'/CAD/Part_090/Solid_002'],default_lift_m=CONFIG['lift_m'],camera_mast_length_m=rod_length,camera_optical_center_above_mast_bottom_m=camera_height,camera_mast_bottom_world_z_m=float(rp[:,2].min()),camera_mast_top_world_z_m=float(rp[:,2].max()),revision=REVISION,bundled_piper_files_verified=len(preserved),cad_components=len(CAD['parts']),cad_triangles=sum(r['triangles'] for r in CAD['parts']),arm_spacing_m=float(np.linalg.norm(centers[0]-centers[1])),lift_checked_m=mounts,max_fk_error_m=max_fk,max_mount_bore_error_m=max_bore,max_mount_sole_gap_m=max_sole,ground_correction_m=GROUND,max_fixed_revolute_anchor_error_m=max_anchor,unresolved_dependencies=[],evidence='USD geometry, transforms and dependency checks; runtime physics recorded separately')
 report['initial_arm_and_gripper_positions']='all zero';report['cameras']=camera_report
 (OUTPUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print('VERIFIED',json.dumps(report),flush=True)

def open_scene(physics=False):
 ctx=omni.usd.get_context();assert ctx.open_stage(str(ASSETS/('SplitAlohaSim.usda' if physics else 'SplitAlohaPreview.usda')))
 settings=carb.settings.get_settings()
 configure_rendering({'iso':200.,'f_number':4.,'shutter':60.},
                     quality='interactive' if a.command=='view' else 'offline')
 for key,val in [('/app/viewport/grid/enabled',False),('/persistent/app/viewport/displayOptions',0)]:settings.set(key,val)
 from omni.kit.viewport.utility import get_active_viewport
 view=get_active_viewport()
 if view:view.camera_path='/World/Cameras/ThreeQuarter';view.resolution=(a.width,a.height)
 for _ in range(30):app.update()
 return ctx.get_stage()

def demo(t):
 phase=2*np.pi*t/8;q=np.array(CONFIG['arm_pose_deg'],dtype=float)
 q+=np.array([12*np.sin(phase),8*(1-np.cos(phase))/2,-12*(1-np.cos(phase))/2,8*np.sin(phase),5*(1-np.cos(phase))/2,10*np.sin(phase)])
 return q,CONFIG['jaw_half_travel_m']+.012*(1-np.cos(phase))/2,CONFIG['lift_m']+.18*(1-np.cos(phase))/2

def render():
 import omni.replicator.core as rep
 from PIL import Image,ImageDraw
 stage=open_scene();images=[]
 for name in (a.views or VIEWS):
  product=rep.create.render_product('/World/Cameras/'+name,(a.width,a.height));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
  capture_state()
  pixels=np.asarray(rgb.get_data());assert pixels.shape[:2]==(a.height,a.width)
  im=Image.fromarray(pixels[...,:3]);im.save(OUTPUT/f'{name}.png');images.append((name,im));rgb.detach(product);product.destroy();print('RENDERED',name,flush=True)
 if a.views:
  from PIL import Image
  images=[(name,Image.open(OUTPUT/f'{name}.png').copy()) for name in VIEWS if (OUTPUT/f'{name}.png').exists()]
 sheet=Image.new('RGB',(a.width*3,(a.height+32)*math.ceil(len(images)/3)),'#24292f');draw=ImageDraw.Draw(sheet)
 for i,(name,im) in enumerate(images):
  x=(i%3)*a.width;y=(i//3)*(a.height+32);sheet.paste(im,(x,y+32));draw.text((x+12,y+9),name,fill='white')
 sheet.save(OUTPUT/'SplitAlohaViews.jpg',quality=93)

def simulate():
 stage=open_scene(True)
 from isaacsim.core.api import World
 from isaacsim.core.prims import Articulation
 world=World(physics_dt=1/120,rendering_dt=1/60,stage_units_in_meters=1)
 robot=Articulation(prim_paths_expr=ROOT,name='split_aloha');world.scene.add(robot);world.reset()
 names=robot.dof_names;print('PHYSX DOFS',names,flush=True);assert len(names)==17,names
 targets=np.array(robot.get_joint_positions()[0]);initial=targets.copy();peaks=np.zeros(len(names));max_error=0
 assert all(abs(initial[i])<1e-6 for i,n in enumerate(names) if n!='lifting_joint'),('Nonzero initial arm/gripper',initial)
 assert abs(initial[names.index('lifting_joint')]-CONFIG['lift_m'])<1e-6
 count=a.frames or (480 if a.command=='simulate' or a.headless else 0)
 arms=[piper_at(stage,side) for side in SIDES]
 # A defined target step provides a reproducible actuator response measurement.
 for i,n in enumerate(names):
  if n=='lifting_joint':targets[i]=-.45
  elif n.endswith('joint1'):targets[i]=np.deg2rad(8)
  elif n.endswith('joint2'):targets[i]+=np.deg2rad(6)
  elif n.endswith('joint3'):targets[i]-=np.deg2rad(6)
  elif n.endswith('joint4'):targets[i]=np.deg2rad(8)
  elif n.endswith('joint5'):targets[i]+=np.deg2rad(5)
  elif n.endswith('joint6'):targets[i]=np.deg2rad(10)
  elif n.endswith('joint7'):targets[i]=.018
  elif n.endswith('joint8'):targets[i]=-.018
 if a.command=='view' and not a.demo:targets=initial.copy()
 robot.set_joint_position_targets(targets[None,:])
 window=None
 camera_ui=None
 if a.command=='view' and not a.headless:
  from aloha_camera_ui import CameraUI
  camera_ui=CameraUI(stage)
 if a.command=='view' and not a.headless and not a.demo:
  import omni.ui as ui
  window=ui.Window('Split Aloha | PhysX drives',width=420,height=600)
  def change(index,model):
   targets[index]=model.as_float if index==names.index('lifting_joint') or 'joint7' in names[index] or 'joint8' in names[index] else np.deg2rad(model.as_float)
   robot.set_joint_position_targets(targets[None,:])
  with window.frame:
   with ui.VStack(spacing=5):
    for i,n in enumerate(names):
     slide=n=='lifting_joint' or n.endswith(('joint7','joint8'))
     j=stage.GetPrimAtPath(ROOT+'/Joints/'+n)
     low=j.GetAttribute('physics:lowerLimit').Get();high=j.GetAttribute('physics:upperLimit').Get()
     with ui.HStack(height=26):
      ui.Label(n,width=150);slider=ui.FloatSlider(min=float(low),max=float(high));slider.model.set_value(float(initial[i] if slide else np.rad2deg(initial[i])))
      slider.model.add_value_changed_fn(lambda model,index=i:change(index,model))
  if camera_ui:camera_ui.joint_window=window
 frame=0
 while app.is_running() and (not count or frame<count):
  if a.demo:
   pose,jaw,lift=demo(frame/60)
   for i,n in enumerate(names):
    if n=='lifting_joint':targets[i]=lift
    elif n.endswith('joint7'):targets[i]=jaw
    elif n.endswith('joint8'):targets[i]=-jaw
    else:targets[i]=np.deg2rad(pose[int(n[-1])-1])
   robot.set_joint_position_targets(targets[None,:])
  world.step(render=True);q=np.array(robot.get_joint_positions()[0]);assert np.isfinite(q).all(),q
  if frame%4==0:
   with Usd.EditContext(stage,stage.GetSessionLayer()):
    update_chains(stage,float(q[names.index('lifting_joint')]))
    for arm,side in zip(arms,SIDES):
     pose=[q[names.index(side+f'_joint{j}')]*180/np.pi for j in range(1,7)]
     jaw=float(np.clip(q[names.index(side+'_joint7')],0,.035));arm.set_pose(pose,jaw)
  if camera_ui:camera_ui.update(world.current_time)
  peaks=np.maximum(peaks,np.abs(q-initial));frame+=1
 final=np.array(robot.get_joint_positions()[0]);error=abs(final-targets)
 report=dict(frames=frame,dof_names=names,initial=initial.tolist(),target=targets.tolist(),final=final.tolist(),max_target_error_rad_or_m=float(error.max()),peak_motion_rad_or_m=peaks.tolist(),base_fixed=True,evidence='Actual Isaac Sim PhysX stepping; joints read from tensor API')
 linear=[i for i,n in enumerate(names) if n=='lifting_joint' or n.endswith(('joint7','joint8'))]
 report['max_linear_target_error_m']=float(max(error[i] for i in linear))
 report['max_angular_target_error_rad']=float(max(e for i,e in enumerate(error) if i not in linear))
 report_path='physics_verification.json' if a.command=='simulate' and not a.demo else 'physics_viewer.json'
 (OUTPUT/report_path).write_text(json.dumps(report,indent=2)+'\n')
 if a.command=='simulate' and not a.demo:
  assert max(error)<.025,report
  assert peaks[names.index('lifting_joint')]>.05,report
  for i,n in enumerate(names):assert peaks[i]>(.005 if n.endswith(('joint7','joint8')) else .03),(n,peaks[i])
 print('PHYSICS VERIFIED',json.dumps(report),flush=True)
 if a.command=='simulate':
  import omni.replicator.core as rep
  from PIL import Image
  product=rep.create.render_product('/World/Cameras/ThreeQuarter',(a.width,a.height));rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
  capture_state()
  Image.fromarray(np.asarray(rgb.get_data())[...,:3]).save(OUTPUT/'PhysicsPose.png');rgb.detach(product);product.destroy()
 world.stop()
 if camera_ui:
  if a.camera_ui_test:verify_live_ui(camera_ui,frame)
  camera_ui.close()

def verify_live_ui(camera_ui,frames):
 assert camera_ui.streams.sequence>0 and len(camera_ui.streams.latest)==6
 assert camera_ui.last_uploaded_sequence==camera_ui.streams.sequence
 report={'frames':frames,'samples':camera_ui.streams.sequence,'displayed_sequence':camera_ui.last_uploaded_sequence,
         'timestamps_s':camera_ui.streams.timestamps,'streams':[name+'/'+stream for name,stream in camera_ui.streams.latest]}
 suffix='physics' if a.physics else 'kinematic'
 (OUTPUT/f'live_ui_{suffix}.json').write_text(json.dumps(report,indent=2)+'\n')
 capture_ui(OUTPUT/f'CameraUI_{suffix}.png')
 print('LIVE UI VERIFIED',json.dumps(report),flush=True)

def capture_ui(path):
 import omni.kit.renderer.capture
 capture_api=omni.kit.renderer.capture.acquire_renderer_capture_interface()
 capture_api.capture_next_frame_swapchain(str(path))
 for _ in range(3):app.update()
 capture_api.wait_async_capture()

def view():
 if a.physics:return simulate()
 stage=open_scene();arms=[piper_at(stage,side) for side in SIDES] if a.demo or not a.headless else []
 window=None
 camera_ui=None
 if not a.headless:
  from aloha_camera_ui import CameraUI
  camera_ui=CameraUI(stage)
 if not a.headless and not a.demo:
  import omni.ui as ui
  models=[];jaw=[]
  def update(_=None):
   with Usd.EditContext(stage,stage.GetSessionLayer()):
    set_lift(stage,lift_slider.model.as_float)
    for arm,vals,grip in zip(arms,models,jaw):arm.set_pose([m.as_float for m in vals],grip.as_float/2000)
  window=ui.Window('Split Aloha | lift and dual Piper',width=420,height=630)
  with window.frame:
   with ui.VStack(spacing=5):
    ui.Label('Lift offset (m)',height=22);lift_slider=ui.FloatSlider(min=-.6,max=0,height=24);lift_slider.model.set_value(CONFIG['lift_m'])
    for arm,side in zip(arms,SIDES):
     ui.Label(side,height=26);vals=[]
     for j,value in enumerate(CONFIG['arm_pose_deg']):
      with ui.HStack(height=23):
       ui.Label(f'J{j+1}',width=30);low,high=np.rad2deg(arm.model.jnt_range[j]);slider=ui.FloatSlider(min=float(low),max=float(high));slider.model.set_value(value);vals.append(slider.model)
     with ui.HStack(height=23):
      ui.Label('Jaw mm',width=60);slider=ui.FloatSlider(min=0,max=70);slider.model.set_value(CONFIG['jaw_half_travel_m']*2000);jaw.append(slider.model)
     models.append(vals)
    for m in [lift_slider.model,*jaw,*[m for values in models for m in values]]:m.add_value_changed_fn(update)
  update()
  if camera_ui:camera_ui.joint_window=window
 frame=0
 while app.is_running() and (not a.frames or frame<a.frames):
  if a.demo:
   q,j,l=demo(frame/60)
   with Usd.EditContext(stage,stage.GetSessionLayer()):
    set_lift(stage,l)
    for arm in arms:arm.set_pose(q,j)
  app.update()
  if camera_ui:camera_ui.update(frame/60)
  frame+=1
 if camera_ui:
  if a.camera_ui_test:verify_live_ui(camera_ui,frame)
  camera_ui.close()
 print('VIEWER CLOSED',frame,flush=True)

def capture():
 from aloha_cameras import CameraStreams,NAMES,apply_camera,verify_cameras,camera_path
 from PIL import Image,ImageDraw
 import copy
 stage=open_scene();streams=CameraStreams(stage)
 report={'cameras':verify_cameras(stage),'fps':30,'frames':a.frames or 1}
 if a.camera_ui_test:
  from aloha_camera_ui import CameraUI,save_settings
  ui=CameraUI(stage,streams)
  ui.form.call_build_fn()
  for _ in range(5):app.update()
  name=NAMES[0];old=copy.deepcopy(ui.settings[name])
  initial_matrix=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(camera_path(stage,name))))
  ui.controls[name,'offset_m',0].set_value(12.)
  ui.controls[name,'rpy_deg',1].set_value(9.)
  ui.controls[name,'color',0].set_value(old['color']['intrinsics'][0]+20)
  ui.controls[name,'show_depth_frustum',None].set_value(True)
  for _ in range(3):app.update()
  assert ui.settings[name]['offset_m'][0]==.012
  assert ui.settings[name]['rpy_deg'][1]==9.
  assert ui.settings[name]['color']['intrinsics'][0]==old['color']['intrinsics'][0]+20
  assert not np.array_equal(initial_matrix,np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(camera_path(stage,name)))))
  testfile=OUTPUT/'camera_ui_saved_test.json';testfile.write_text(json.dumps(CONFIG))
  save_settings(ui.settings,testfile)
  assert json.loads(testfile.read_text())['cameras']==ui.settings
  ui.reset();assert ui.settings[name]==old
  save_settings(ui.settings)
  verify_cameras(Usd.Stage.Open(str(ASSETS/'SplitAloha.usdc')))
  report['ui_controls_and_persistence']='passed: translation, rotation, intrinsics, depth-frustum toggle, save/reload, reset'
 else:ui=None
 dest=a.output_dir or OUTPUT/'cameras';dest.mkdir(parents=True,exist_ok=True)
 arms=[piper_at(stage,side) for side in SIDES] if a.demo else []
 capture_state()
 for frame in range(a.frames or 1):
  t=frame/30
  if a.demo:
   q,j,l=demo(t)
   with Usd.EditContext(stage,stage.GetSessionLayer()):
    set_lift(stage,l)
    for arm in arms:arm.set_pose(q,j)
  capture_state()
  assert streams.sample(t,force=True),'Camera render products did not return images'
  streams.save_snapshot(dest,frame)
  if ui:ui.update(t)
 assert len(streams.timestamps)==(a.frames or 1)
 assert len(streams.timestamps)==1 or np.allclose(np.diff(streams.timestamps),1/30,atol=1e-10)
 report['timestamps_s']=streams.timestamps
 report['images']={}
 for (name,stream),arr in streams.latest.items():
  assert arr.shape[:2]==((480,640) if stream=='color' else (400,640))
  if stream=='color':assert np.std(arr[:,:,:3])>1,(name,'empty RGB')
  else:assert np.count_nonzero(np.isfinite(arr)&(arr>0))>100,(name,'empty depth')
  report['images'][name+'/'+stream]={'shape':list(arr.shape),'valid_pixels':int(np.isfinite(arr).sum()),'min':float(np.nanmin(arr)),'max_finite':float(np.max(arr[np.isfinite(arr)]))}
 sheet=Image.new('RGB',(1280,3*512),'#20252b');draw=ImageDraw.Draw(sheet)
 for i,name in enumerate(NAMES):
  sheet.paste(Image.fromarray(streams.latest[name,'color'][:,:,:3]),(0,i*512+32))
  depth=streams.latest[name,'depth'];valid=np.isfinite(depth)&(depth>0)
  grey=np.zeros(depth.shape,np.uint8);grey[valid]=np.uint8(255*np.clip(1-depth[valid]/5,0,1))
  sheet.paste(Image.fromarray(grey).convert('RGB'),(640,i*512+32));draw.text((10,i*512+10),name+' RGB 640x480 | depth 640x400',fill='white')
 sheet.save(OUTPUT/'CameraViews.jpg',quality=92)
 if ui and not a.headless:
  assert ui.last_uploaded_sequence==streams.sequence
  capture_ui(OUTPUT/'CameraUI.png')
 (OUTPUT/'camera_verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print('CAMERAS VERIFIED',json.dumps(report),flush=True)
 if ui:ui.close()
 else:streams.close()

try:
 OUTPUT.mkdir(parents=True, exist_ok=True)
 if a.command=='build' or a.rebuild or not (ASSETS/'SplitAloha.usdc').exists():build()
 if a.command in ('build','verify'):verify()
 if a.command=='render':render()
 elif a.command=='view':view()
 elif a.command=='simulate':simulate()
 elif a.command=='capture':capture()
except Exception:
 import traceback;traceback.print_exc();sys.stderr.flush();raise
finally:app.close(exit_code=1 if sys.exc_info()[0] else 0)
