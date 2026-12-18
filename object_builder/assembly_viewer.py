"""Render/inspect a composed scene and replay recorded connector trajectories."""
import argparse
from pathlib import Path
import sys
if not __package__:sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from object_builder.io_utils import read, write, digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--recipe',type=Path,required=True);parser.add_argument('--output',type=Path)
    parser.add_argument('--trajectory',type=Path);parser.add_argument('--headless',action='store_true')
    parser.add_argument('--gui-seconds',type=float,default=0)
    args=parser.parse_args()
    from object_builder.simulator_lock import simulator_lock
    guard=simulator_lock();guard.__enter__()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':args.headless,'multi_gpu':False,'renderer':'RayTracedLighting'})
    try:
        import time
        import numpy as np
        import omni.usd,omni.kit.app,omni.replicator.core as rep
        from pxr import UsdGeom,UsdLux,Gf
        from PIL import Image
        from isaacsim.core.rendering_manager import RenderingManager
        omni.usd.get_context().open_stage(str(args.stage.resolve()))
        for _ in range(20):app.update()
        stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
        # Viewer-only inspection lighting keeps black polymer detail legible;
        # it does not modify the delivered geometry or physical scene layers.
        UsdLux.DomeLight.Get(stage,'/World/Ambient').GetIntensityAttr().Set(650.)
        inspection_key=UsdLux.DistantLight.Define(stage,'/World/InspectionKey')
        inspection_key.CreateIntensityAttr(1800.)
        inspection_key.AddRotateXYZOp().Set(Gf.Vec3f(25,-30,-30))
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate('isaacsim.sensors.experimental.rtx',True)
        from isaacsim.sensors.experimental.rtx import RtxCamera,CameraSensor
        recipe=read(args.recipe);camera=RtxCamera('/World/Camera',tick_rate=0.)
        sensor=CameraSensor(camera,resolution=(900,1200),annotators=['rgba'])
        def pose(view):
            prim=UsdGeom.Camera(stage.GetPrimAtPath('/World/Camera'))
            prim.GetFocalLengthAttr().Set(float(view.get('focal_length_mm',36.)))
            prim.GetHorizontalApertureAttr().Set(36.);prim.GetVerticalApertureAttr().Set(27.)
            matrix=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view['eye_m']),Gf.Vec3d(*view['target_m']),Gf.Vec3d(0,0,1)).GetInverse()
            q=matrix.ExtractRotationQuat();camera.camera.set_world_poses(positions=np.array([view['eye_m']]),orientations=np.array([[q.GetReal(),*q.GetImaginary()]]))
        def pixels():
            for _ in range(3):app.update();RenderingManager.render()
            for _ in range(2):rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=False);RenderingManager.render()
            data,_=sensor.get_data('rgba')
            if data is None:raise ValueError('camera produced no image')
            return data.numpy()[:,:,:3].copy()
        moving=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Connector/Links/'+recipe['moving_link']))
        def set_position(position):
            from object_builder.geometry_tools import sample_route
            from object_builder.geometry import tube
            moving.ClearXformOpOrder();moving.AddTranslateOp().Set(Gf.Vec3d(*position))
            controls=np.array(recipe['cable_controls_m'],dtype=float)
            controls[0]=np.array(position)+recipe['anchor_point_m'];controls[1]+=controls[0]-np.array(recipe['cable_controls_m'][0])
            points,faces=tube(sample_route(controls.tolist(),20),recipe['cable_radius_m'],20)
            mesh=UsdGeom.Mesh.Get(stage,'/World/Connector/'+recipe['cable_path']);mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in points])
        report={'status':'RENDERED','stage_sha256':digest(args.stage),'recipe_sha256':digest(args.recipe),'images':[],
                'display_lighting':{'dome_intensity':650.,'inspection_distant_intensity':1800.,'session_layer_only':True},
                'physics':'NOT_EXECUTED_IN_VIEWER','scope':'RTX rendering; optional playback uses a separately recorded PhysX trajectory'}
        if args.output:
            args.output.mkdir(parents=True,exist_ok=True)
            for view in recipe['views']:
                pose(view);image=pixels();name=view['id']+'.png';Image.fromarray(image).save(args.output/name)
                report['images'].append({'path':name,'sha256':digest(args.output/name),'pixel_std':float(image.std())})
            if args.trajectory:
                from object_builder.motion import encode_video
                data=read(args.trajectory);rows=np.array(data['samples']);frames=[]
                pose(recipe['motion_view'])
                for i,row in enumerate(rows[::12]):
                    set_position(row[4:7]);name=f'motion-{i:04d}.png';Image.fromarray(pixels()).save(args.output/name);frames.append(name)
                report['replay']={**encode_video(args.output,frames,'computer-insertion.mp4',20),
                                  'trajectory_sha256':digest(args.trajectory),'source':'recorded PhysX positions; kinematic visual replay'}
            write(args.output/'report.json',report)
        pose(recipe['views'][0])
        if not args.headless:
            from omni.kit.viewport.utility import get_active_viewport
            viewport=get_active_viewport()
            if viewport:viewport.set_active_camera('/World/Camera')
            begin=time.monotonic()
            replay=read(args.trajectory)['samples'] if args.trajectory else None
            replay=np.asarray(replay) if replay else None
            previous=-1
            while app.is_running() and (not args.gui_seconds or time.monotonic()-begin<args.gui_seconds):
                if replay is not None:
                    times=replay[:,2]-replay[0,2]
                    elapsed=(time.monotonic()-begin)%max(times[-1],.001)
                    index=min(len(times)-1,int(np.searchsorted(times,elapsed)))
                    index=index//10*10
                    if index!=previous:
                        set_position(replay[index,4:7]);previous=index
                app.update()
    finally:
        app.close();guard.__exit__(None,None,None)


if __name__=='__main__':main()
