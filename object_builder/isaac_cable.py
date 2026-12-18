"""Routed visual cable update, matching the PiPER curve approach, not dynamics."""
def update_cables(stage, geometry, anchor_matrices=None):
    import numpy as np
    from pxr import UsdGeom, Gf
    from .geometry_tools import sample_route
    from .geometry import tube
    cache=UsdGeom.XformCache();reports=[]
    for record in geometry['meshes']:
        data=record.get('cable')
        if not data or not data.get('anchor_link'):continue
        own=cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Object/Links/'+record['link']))
        anchor_path='/World/Object/Links/'+data['anchor_link']
        if anchor_matrices and data['anchor_link'] in anchor_matrices:
            matrix=np.asarray(anchor_matrices[data['anchor_link']])
            start=(matrix@np.r_[data['anchor_point_m'],1])[:3]
        else:
            anchor=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(anchor_path))
            start=np.array(anchor.Transform(Gf.Vec3d(*data['anchor_point_m'])))
        controls=np.array(data['controls_m'],dtype=float)
        first=np.array(own.Transform(Gf.Vec3d(*controls[0])))
        delta=start-first
        local_delta=np.array(own.GetInverse().TransformDir(Gf.Vec3d(*delta)))
        controls[0]+=local_delta
        if len(controls)>2:controls[1]+=local_delta
        points=np.array(sample_route(controls.tolist(),data['subdivisions']))
        if 'floor_z_m' in data:
            points[:,2]=np.maximum(points[:,2],data['floor_z_m']+data['radius_m'])
        vertices,faces=tube(points.tolist(),data['radius_m'])
        prim=UsdGeom.Mesh.Get(stage,'/World/Object/Links/'+record['link']+'/'+record['id'])
        prim.GetPointsAttr().Set([Gf.Vec3f(*v) for v in vertices])
        reports.append({'id':record['id'],'length_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
                        'anchor_world_m':start.tolist(),'scope':'routed visual cable; no elastic/contact dynamics'})
    return reports
