"""Contact geometry overrides authored into a task composition only."""
import numpy as np


def use_visible_finger_hulls(stage, friction=None, approximation='convexHull'):
    """Use the same per-mesh convex finger surfaces as visual reconstruction.

    Imported fingertip boxes omit up to 20 mm of visible material. Keeping
    those proxies while fitting against visible meshes yields false contact.
    The source robot asset stays unchanged; each episode records this policy.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
    from envs.common.scene import matrix
    if approximation not in ('convexHull','convexDecomposition'):
        raise ValueError('Unsupported finger collision approximation')
    result=[]
    material=None
    if friction is not None:
        if not np.isfinite(friction) or friction < 0:
            raise ValueError('Finger friction must be finite and nonnegative')
        material=UsdShade.Material.Define(stage,'/World/ReplayFingerMaterial')
        physical=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physical.CreateStaticFrictionAttr(float(friction))
        physical.CreateDynamicFrictionAttr(float(friction))
        physical.CreateRestitutionAttr(0.)
    for arm in ('LeftArm','RightArm'):
        wrist=f'/World/Robot/Lift/{arm}/Piper/base_link/link1/link2/link3/link4/link5/link6'
        for finger in ('link7','link8'):
            root=wrist+'/'+finger
            inverse=np.linalg.inv(matrix(stage,root))
            meshes=[]
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                if (prim.IsA(UsdGeom.Mesh) and '/Geom_' in str(prim.GetPath())
                        and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible'):
                    meshes.append(prim)
            for index,prim in enumerate(meshes):
                source=UsdGeom.Mesh(prim)
                points=np.asarray(source.GetPointsAttr().Get(),dtype=float)
                pose=inverse@matrix(stage,str(prim.GetPath()))
                points=points@pose[:3,:3].T+pose[:3,3]
                path=root+f'/VisibleContact_{index}'
                mesh=UsdGeom.Mesh.Define(stage,path)
                mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in points])
                mesh.CreateFaceVertexCountsAttr(source.GetFaceVertexCountsAttr().Get())
                mesh.CreateFaceVertexIndicesAttr(source.GetFaceVertexIndicesAttr().Get())
                mesh.CreateVisibilityAttr('invisible')
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                if material is not None:
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material,materialPurpose='physics')
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(approximation)
                api=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
                api.CreateContactOffsetAttr(.0002);api.CreateRestOffsetAttr(0.)
                result.append(path)
    return result


def closed_finger_vertices(stage, arm, ik):
    """Visible finger vertices in wrist coordinates at the closed jaw state."""
    import mujoco as mj
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull
    from envs.common.scene import matrix
    wrist=f'/World/Robot/Lift/{arm}/Piper/base_link/link1/link2/link3/link4/link5/link6'
    data=mj.MjData(ik.model)
    mj.mj_forward(ik.model,data)
    def pose(name):
        body=ik.model.body(name).id
        T=np.eye(4);T[:3,:3]=data.xmat[body].reshape(3,3);T[:3,3]=data.xpos[body]
        return T
    inverse_wrist=np.linalg.inv(pose('link6'))
    vertices=[]
    for finger in ('link7','link8'):
        root=wrist+'/'+finger
        inverse=np.linalg.inv(matrix(stage,root))
        closed=inverse_wrist@pose(finger)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if (prim.IsA(UsdGeom.Mesh) and '/Geom_' in str(prim.GetPath())
                    and UsdGeom.Imageable(prim).ComputeVisibility()!='invisible'):
                points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                T=closed@inverse@matrix(stage,str(prim.GetPath()))
                vertices.extend(points@T[:3,:3].T+T[:3,3])
    vertices=np.asarray(vertices)
    return vertices[ConvexHull(vertices).vertices]
