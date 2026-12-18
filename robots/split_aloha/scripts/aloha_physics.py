"""PhysX manipulation articulation layered over the unmodified visual assembly.

Fixed chassis by default. Inertia is a source/engineering estimate, not calibrated.
"""
import json
from paths import ASSETS
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
from piper.geometry import Scene, quat
from aloha_model import HERE, CONFIG, ROOT, BASE, LIFT, CAD, SIDES, GROUND, piper_at

def qf(matrix):return quat(Rotation.from_matrix(np.array(matrix)))

def rigid(stage,path,mass,center,inertia=(.01,.01,.01),axes=None):
 prim=stage.GetPrimAtPath(path);UsdPhysics.RigidBodyAPI.Apply(prim)
 m=UsdPhysics.MassAPI.Apply(prim);m.CreateMassAttr(float(mass));m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float,center)))
 m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float,inertia)))
 if axes is not None:m.CreatePrincipalAxesAttr(quat(axes))
 body=PhysxSchema.PhysxRigidBodyAPI.Apply(prim);body.CreateSolverPositionIterationCountAttr(16);body.CreateSolverVelocityIterationCountAttr(4)

def joint(stage,name,body0,body1,kind='fixed',pos0=(0,0,0),pos1=(0,0,0),rot0=None,rot1=None,limits=None,target=0,kp=100,kd=10,force=100):
 cls={'fixed':UsdPhysics.FixedJoint,'hinge':UsdPhysics.RevoluteJoint,'slide':UsdPhysics.PrismaticJoint}[kind]
 j=cls.Define(stage,ROOT+'/Joints/'+name)
 if body0:j.CreateBody0Rel().SetTargets([body0])
 j.CreateBody1Rel().SetTargets([body1]);j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,pos0)));j.CreateLocalPos1Attr(Gf.Vec3f(*map(float,pos1)))
 j.CreateLocalRot0Attr(quat(rot0 or Rotation.identity()));j.CreateLocalRot1Attr(quat(rot1 or Rotation.identity()))
 j.CreateCollisionEnabledAttr(False)
 if kind!='fixed':
  j.CreateAxisAttr('Z')
  if limits is not None:j.CreateLowerLimitAttr(float(limits[0]));j.CreateUpperLimitAttr(float(limits[1]))
  drive=UsdPhysics.DriveAPI.Apply(j.GetPrim(),'angular' if kind=='hinge' else 'linear');drive.CreateTypeAttr('force')
  drive.CreateStiffnessAttr(float(kp));drive.CreateDampingAttr(float(kd));drive.CreateMaxForceAttr(float(force));drive.CreateTargetPositionAttr(float(target))
 return j

def add_collision_mesh(stage,path):
 prim=stage.GetPrimAtPath(path);UsdPhysics.CollisionAPI.Apply(prim);UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
 UsdGeom.Imageable(prim).CreatePurposeAttr('guide')

def build_physics():
 stage=Usd.Stage.CreateNew(str(ASSETS/'SplitAlohaPhysics.usdc'));world=UsdGeom.Xform.Define(stage,'/World');world.GetPrim().GetReferences().AddReference('./SplitAloha.usdc');stage.SetDefaultPrim(world.GetPrim())
 UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z');scene=Scene(stage)
 ps=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');ps.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));ps.CreateGravityMagnitudeAttr(9.81)
 schema=PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim());schema.CreateTimeStepsPerSecondAttr(120);schema.CreateEnableGPUDynamicsAttr(False)
 root=UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(ROOT));pa=PhysxSchema.PhysxArticulationAPI.Apply(root.GetPrim());pa.CreateEnabledSelfCollisionsAttr(False)
 rigid(stage,BASE,45,(0,0,.6),(.8,.8,.6));joint(stage,'WorldAnchor',None,BASE,pos0=(0,0,-GROUND))
 rigid(stage,LIFT,6,(.28,0,1.55),(.12,.3,.25))
 joint(stage,'lifting_joint',BASE,LIFT,'slide',limits=CONFIG['lift_range_m'],target=CONFIG['lift_m'],kp=CONFIG['physics']['lift_stiffness'],kd=CONFIG['physics']['lift_damping'],force=2500)
 # Use a compact shell proxy for chassis contact, not its high-detail CAD triangles.
 scene.material('Collision',(.2,.3,.5),.6,0)
 ob=scene.box(BASE+'/CollisionProxy',[0,0,.35],[.78,.49,.68],'Collision',.002);UsdPhysics.CollisionAPI.Apply(ob.GetPrim());UsdGeom.Imageable(ob).CreatePurposeAttr('guide')
 UsdPhysics.MeshCollisionAPI.Apply(ob.GetPrim()).CreateApproximationAttr('convexHull')
 records=[]
 for side,center in zip(SIDES,CAD['arm_base_centers_m']):
  arm=piper_at(stage,side);arm.set_pose(CONFIG['arm_pose_deg'],CONFIG['jaw_half_travel_m'])
  m=arm.model;d=arm.data;cache=UsdGeom.XformCache()
  # Compute ALL initial world transforms before overriding nested rigid bodies.
  initial={i:cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) for i,path in arm.paths.items() if i}
  for i,path in arm.paths.items():
   if not i:continue
   x=UsdGeom.Xformable(stage.GetPrimAtPath(path));x.ClearXformOpOrder();x.SetResetXformStack(True);x.AddTransformOp(opSuffix='physicsInitial').Set(initial[i])
   iq=np.roll(m.body_iquat[i],-1);rigid(stage,path,m.body_mass[i],m.body_ipos[i],m.body_inertia[i],Rotation.from_quat(iq))
  joint(stage,side+'_mount',LIFT,arm.named_paths['base_link'],pos0=center)
  for i,path in arm.paths.items():
   if not i or not m.body_jntnum[i]:continue
   jid=m.body_jntadr[i];axis=m.jnt_axis[jid]
   axisrot=Rotation.identity() if axis[2]>0 else Rotation.from_euler('x',180,degrees=True)
   parent=arm.paths[m.body_parentid[i]];base_rot=Rotation.from_quat(np.roll(m.body_quat[i],-1))
   slide=m.jnt_type[jid]==2;kind='slide' if slide else 'hinge';scale=1 if slide else 180/np.pi
   low,high=m.jnt_range[jid]*scale;target=d.qpos[m.jnt_qposadr[jid]]*scale
   name=side+'_'+m.joint(jid).name
   joint(stage,name,parent,path,kind,pos0=m.body_pos[i],rot0=base_rot*axisrot,rot1=axisrot,limits=(low,high),target=target,kp=1800 if slide else 160,kd=90 if slide else 16,force=15 if slide else 100)
   records.append(dict(name=name,type=kind,limits=[float(low),float(high)],source_joint=m.joint(jid).name))
  # Source collision mesh/primitive geometry; no external camera/label collisions.
  for gid in range(m.ngeom):
   if m.geom_group[gid]!=3:continue
   body=arm.paths[m.geom_bodyid[gid]];path=body+'/Collision_'+str(gid);typ=m.geom_type[gid]
   from source_physics import collision_geom
   collision_geom(scene,m,gid,path)
 stage.GetPrimAtPath(ROOT).SetCustomDataByKey('physicsEvidence',{'chassisMassKg':45.,'carriageMassKg':6.,'massStatus':'Engineering estimates; no real-robot identification','baseFixed':True,'wheels':'CAD appearance; wheel dynamics not configured','cables':'Visual updates through runtime controller; no rope dynamics'})
 stage.GetRootLayer().Save()
 (HERE/'assets/physics_manifest.json').write_text(json.dumps(dict(backend='Isaac Sim 6.2 / PhysX',base_fixed=True,independent_dofs=17,joints=records,limitations=['Fixed chassis; wheels are visual geometry.','Mass/inertia, drive gains and friction are not calibrated.','No cable elasticity or LiDAR simulation; camera distortion and RGB-depth extrinsics are uncalibrated.','Self collision disabled; collision geometry is approximate.']),indent=2)+'\n')
 return stage
