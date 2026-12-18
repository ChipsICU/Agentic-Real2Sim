"""Convert the preserved Piper source's collision geometry into USD."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, UsdGeom, UsdPhysics
import mujoco as mj

def collision_geom(scene,m,gid,path):
 typ=m.geom_type[gid];size=m.geom_size[gid];rot=Rotation.from_quat(np.roll(m.geom_quat[gid],-1))
 if typ==mj.mjtGeom.mjGEOM_MESH:
  mid=m.geom_dataid[gid];v=m.mesh_vertadr[mid];f=m.mesh_faceadr[mid]
  ob=scene.mesh(path,m.mesh_vert[v:v+m.mesh_vertnum[mid]],m.mesh_face[f:f+m.mesh_facenum[mid]],'Collision')
  scene.transform(ob,m.geom_pos[gid],rot)
  UsdPhysics.MeshCollisionAPI.Apply(ob.GetPrim()).CreateApproximationAttr('convexHull')
 elif typ==mj.mjtGeom.mjGEOM_BOX:
  ob=scene.box(path,m.geom_pos[gid],size*2,'Collision',.0001,rot)
 elif typ==mj.mjtGeom.mjGEOM_CAPSULE:
  ob=UsdGeom.Capsule.Define(scene.s,path);ob.CreateRadiusAttr(float(size[0]));ob.CreateHeightAttr(float(size[1]*2));scene.transform(ob,m.geom_pos[gid],rot)
 else:raise ValueError(('Unsupported source collision',int(typ)))
 UsdPhysics.CollisionAPI.Apply(ob.GetPrim());UsdGeom.Imageable(ob).CreatePurposeAttr('guide')
 if ob.GetPrim().IsA(UsdGeom.Mesh):UsdPhysics.MeshCollisionAPI.Apply(ob.GetPrim()).CreateApproximationAttr('convexHull')
 return ob
