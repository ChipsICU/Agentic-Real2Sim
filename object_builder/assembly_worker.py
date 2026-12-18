"""Compose referenced assets and a real panel opening in a separate USD worker.

This exports visual assembly states; physical evidence belongs to the unchanged
connector pair's independent contact tests, never to this composition step.
"""
import argparse
from pathlib import Path
import sys
if not __package__:sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from object_builder.io_utils import read, write, digest, inside


def compose(recipe_path, output):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdLux, Gf, Sdf
    from object_builder.assembly import cut_rectangle
    from object_builder.geometry_tools import sample_route
    from object_builder.geometry import tube
    recipe=read(recipe_path);output.mkdir(parents=True,exist_ok=True)
    def stage_file(name,inserted):
        stage=Usd.Stage.CreateNew(str(output/name));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/World').GetPrim())
        base=UsdGeom.Xform.Define(stage,'/World/Base');base.GetPrim().GetReferences().AddReference(recipe['base_asset'])
        attachment=UsdGeom.Xform.Define(stage,'/World/Connector');attachment.GetPrim().GetReferences().AddReference(recipe['connector_asset'])
        attachment.AddTransformOp().Set(Gf.Matrix4d(recipe['world_from_connector']).GetTranspose())
        # Cut through the original rear mesh, preserving all other base geometry.
        panel=UsdGeom.Mesh.Get(stage,'/World/Base/'+recipe['panel']['path'])
        if not panel:raise ValueError('named base panel does not exist')
        points=[list(p) for p in panel.GetPointsAttr().Get()]
        indices=list(panel.GetFaceVertexIndicesAttr().Get())
        if any(n!=3 for n in panel.GetFaceVertexCountsAttr().Get()):raise ValueError('panel must be triangulated')
        triangles=[indices[i:i+3] for i in range(0,len(indices),3)]
        st=UsdGeom.PrimvarsAPI(panel).GetPrimvar('st');uv=[list(p) for p in st.Get()] if st else []
        new,faces,tex=cut_rectangle(points,triangles,uv,recipe['panel']['axes'],recipe['panel']['low'],recipe['panel']['high'])
        panel.GetPointsAttr().Set([Gf.Vec3f(*p) for p in new]);panel.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f]);panel.GetFaceVertexCountsAttr().Set([3]*len(faces))
        if st:st.Set([Gf.Vec2f(*p) for p in tex])
        position=recipe['seated_m'] if inserted else recipe['start_m']
        moving=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Connector/Links/'+recipe['moving_link']))
        moving.ClearXformOpOrder();moving.AddTranslateOp().Set(Gf.Vec3d(*position))
        far=recipe.get('far_link')
        if far:
            xf=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Connector/Links/'+far));xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*recipe['far_position_m']))
        controls=np.array(recipe['cable_controls_m'],dtype=float)
        controls[0]=np.array(position)+recipe['anchor_point_m']
        controls[1]+=controls[0]-np.array(recipe['cable_controls_m'][0])
        route=sample_route(controls.tolist(),20);v,f=tube(route,recipe['cable_radius_m'],20)
        cable=UsdGeom.Mesh.Get(stage,'/World/Connector/'+recipe['cable_path'])
        cable.GetPointsAttr().Set([Gf.Vec3f(*p) for p in v]);cable.GetFaceVertexCountsAttr().Set([3]*len(f));cable.GetFaceVertexIndicesAttr().Set([i for face in f for i in face]);cable.GetNormalsAttr().Block()
        # These two exported layouts intentionally do not simulate a second set
        # of unvalidated global joints. The unchanged pair is delivered too.
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        floor=UsdGeom.Cube.Define(stage,'/World/Floor');floor.CreateSizeAttr(1.);floor.AddTranslateOp().Set(Gf.Vec3d(0,0,-.012));floor.AddScaleOp().Set(Gf.Vec3f(4,4,.02));floor.CreateDisplayColorAttr([Gf.Vec3f(.13,.17,.18)])
        dome=UsdLux.DomeLight.Define(stage,'/World/Ambient');dome.CreateIntensityAttr(450.)
        for label,eye,power in [('Key',[.7,.8,1.2],800.),('Fill',[-.8,.2,.8],500.)]:
            light=UsdLux.RectLight.Define(stage,'/World/'+label);light.CreateIntensityAttr(power);light.CreateWidthAttr(.8);light.CreateHeightAttr(.8)
            light.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(0,.16,.2),Gf.Vec3d(0,0,1)).GetInverse())
        cam=UsdGeom.Camera.Define(stage,'/World/Camera');cam.CreateFocalLengthAttr(36.);cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(27.);cam.CreateClippingRangeAttr((.001,100.))
        cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*recipe['views'][0]['eye_m']),Gf.Vec3d(*recipe['views'][0]['target_m']),Gf.Vec3d(0,0,1)).GetInverse())
        stage.GetRootLayer().Save()
        return {'file':name,'panel_triangles_before':len(triangles),'panel_triangles_after':len(faces),'position_m':position,'sha256':digest(output/name)}
    records=[stage_file('computer-plug-inserted.usda',True),stage_file('computer-plug-ready.usda',False)]
    if recipe.get('socket_link'):
        cord=Usd.Stage.CreateNew(str(output/'power-cord.usda'))
        UsdGeom.SetStageUpAxis(cord,'Z');UsdGeom.SetStageMetersPerUnit(cord,1.)
        root=UsdGeom.Xform.Define(cord,'/Cord').GetPrim();cord.SetDefaultPrim(root)
        root.GetReferences().AddReference(recipe['connector_asset'])
        socket=cord.GetPrimAtPath('/Cord/Links/'+recipe['socket_link'])
        cable_path='/Cord/'+recipe['cable_path']
        for child in socket.GetChildren():
            if str(child.GetPath())!=cable_path:UsdGeom.Imageable(child).MakeInvisible()
        for prim in list(cord.Traverse()):
            if prim.IsA(UsdPhysics.Joint):prim.SetActive(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        cord.GetRootLayer().Save()
        records.append({'file':'power-cord.usda','sha256':digest(output/'power-cord.usda'),
                        'scope':'Standalone visual cord layer; paired socket hidden, physical fixture is delivered separately.'})
    write(output/'assembly-report.json',{'status':'COMPOSED','states':records,'recipe_sha256':digest(recipe_path),
          'scope':'Actual panel cut and referenced connector placement; simulator rendering and contact evidence recorded separately.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recipe',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    compose(a.recipe,a.output)
