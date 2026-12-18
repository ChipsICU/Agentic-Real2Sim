"""Actual RTX motion recording; called only inside the Isaac adapter process."""
def record_motions(spec, geometry, stage, output, pose, capture, articulation):
    import math
    import numpy as np
    from pxr import Usd, UsdGeom, Gf
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from isaacsim.core.experimental.utils.backend import use_backend
    from .kinematics import link_transforms
    from .motion import encode_video, temporal_metrics
    from .io_utils import write
    reports=[];views={v['id']:v for v in spec['views']}
    for motion in spec['motions']:
        view=views[motion['view']];pose(view['direction'],view['center_m'],view['size_m'],view.get('camera'))
        frames=[];rois=[];states=[]
        for frame in range(round(motion['duration_s']*motion['fps'])):
            t=frame/motion['fps'];f=(1-math.cos(2*math.pi*t/motion['duration_s']))/2
            q=motion['range'][0]+f*(motion['range'][1]-motion['range'][0])
            if articulation is not None:
                with use_backend('tensor',raise_on_fallback=True):
                    names=list(articulation.dof_names);values=np.zeros((1,len(names)));values[0,names.index(motion['joint'])]=q
                    articulation.set_dof_positions(values);articulation.set_dof_velocities(np.zeros_like(values))
                    SM.get_physics_simulation_view().update_articulations_kinematic();SM.step(update_fabric=True)
                    actual=float(articulation.get_dof_positions().numpy()[0,names.index(motion['joint'])])
            else:
                matrices=link_transforms(spec,{motion['joint']:q})
                for link,matrix in matrices.items():
                    xf=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Object/Links/'+link));xf.ClearXformOpOrder();xf.AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
                actual=q
            name=f'motion-{motion["id"]}-{frame:04d}.png';capture(name,evidence=False);frames.append(name)
            record=next(r for r in geometry['meshes'] if r['source_shape']==motion['tracked_shape'])
            prim=stage.GetPrimAtPath('/World/Object/Links/'+record['link']+'/'+record['id'])
            transform=UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            cam=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'));inverse=cam.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
            uv=[]
            for point in record['vertices_m']:
                p=inverse.Transform(transform.Transform(Gf.Vec3d(*point)));z=max(-p[2],1e-9)
                uv.append([360+720*p[0]/z*cam.GetFocalLengthAttr().Get()/cam.GetHorizontalApertureAttr().Get(),
                           270-540*p[1]/z*cam.GetFocalLengthAttr().Get()/cam.GetVerticalApertureAttr().Get()])
            bounds=np.array(uv);lo=bounds.min(0);hi=bounds.max(0);center=(lo+hi)/2
            lo=center+(lo-center)*.6;hi=center+(hi-center)*.6
            roi=[int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])];rois.append(roi)
            states.append({'frame':frame,'time_s':t,'joint':motion['joint'],'command':q,'actual':actual,'roi_xyxy':roi})
        metrics=temporal_metrics([output/f for f in frames],rois)
        video=encode_video(output,frames,'motion-'+motion['id']+'.mp4',motion['fps'])
        index=max(range(1,len(states)),key=lambda i:abs(metrics['mean_luminance'][i]-metrics['mean_luminance'][i-1]))
        keys=sorted(set([0,len(frames)//4,len(frames)//2,len(frames)-1,index-1,index]))
        report={**motion,**video,**metrics,'keyframes':[frames[i] for i in keys],
                'states_file':'motion-'+motion['id']+'-states.json',
                'motion_source':'kinematic pose playback, not dynamic validation'}
        write(output/report['states_file'],states);write(output/('motion-'+motion['id']+'-report.json'),report);reports.append(report)
    return reports
