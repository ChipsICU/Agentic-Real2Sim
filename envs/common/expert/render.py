"""Render the integrated states with each task's configured cameras."""
import argparse
import os
import json
from pathlib import Path


def render(app, episode, max_frames=None, *, subframes=None):
    import numpy as np
    import omni.usd
    from pxr import UsdGeom, Gf
    from envs.common.playback import disable_physics
    from envs.common.scene import matrix, capture_camera_settings
    from envs.common.rendering import configure_rendering, capture_state, rendering_info
    from robots.split_aloha.cameras import CameraStreams, camera_path
    from robots.split_aloha.attachments import CableBindings
    from envs.peg_insertion.expert.compact import CompactCapture
    episode=Path(episode); report=json.loads((episode/'report.json').read_text())
    if not report.get('simulation_driven'): raise ValueError('Expected a physically integrated episode')
    states=np.load(episode/'visual_states.npz'); paths=states['link_paths'].tolist()
    omni.usd.get_context().open_stage(str(episode/'replay.usda'))
    stage=omni.usd.get_context().get_stage(); stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage); configure_rendering(report['config'].get('rendering',{}),subframes=subframes)
    if report['task'] in ('toolbox', 'computer_plug'):
        from envs.common.object_scene import configure_optics
        configure_optics(report['config'])
    ops=[]
    for path in paths:
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path)); xf.ClearXformOpOrder(); xf.SetResetXformStack(True)
        ops.append(xf.AddTransformOp(opSuffix='physicalCapture'))
    bindings=CableBindings(stage)
    streams=CameraStreams(stage,settings=capture_camera_settings(stage))
    capture=CompactCapture(stage,episode,streams)
    count=len(states['time_s']) if max_frames is None else min(max_frames,len(states['time_s']))
    frames=[]
    max_position_error=0.; max_rotation_error=0.
    from scipy.spatial.transform import Rotation
    try:
        for i in range(count):
            for op,pose in zip(ops,states['link_world'][i]): op.Set(Gf.Matrix4d(pose.T.tolist()))
            if report['task'] == 'computer_plug':
                from envs.computer_plug.scene import update_cable
                update_cable(stage, report['config'])
            bindings.update(); capture_state()
            if i%100==0 or i==count-1:
                for path,expected in zip(paths,states['link_world'][i]):
                    observed=matrix(stage,path)
                    position_error=float(np.linalg.norm(observed[:3,3]-expected[:3,3]))
                    rotation_error=float(Rotation.from_matrix(observed[:3,:3]@expected[:3,:3].T).magnitude())
                    max_position_error=max(max_position_error,position_error)
                    max_rotation_error=max(max_rotation_error,rotation_error)
                    if max(position_error,rotation_error)>1e-6:
                        raise RuntimeError(f'Rendered pose differs from physical state: {path}')
            if not streams.sample(float(states['time_s'][i]),force=True): raise RuntimeError('Missing RGB-D frame')
            capture.camera_poses={name:{kind:matrix(stage,camera_path(stage,name,kind)).tolist()
                                       for kind in ('color','depth')} for name in ('camera_f','camera_l','camera_r')}
            capture.capture(i); frames.append(dict(index=i,time_s=float(states['time_s'][i]),physics_row=i*report['physics_hz']//report['fps']))
            if i%50==0: print('RGBD',i,'/',count,flush=True)
        manifest=capture.finalize(frames,report['status'])
    finally:
        capture.close(); streams.close()
    (episode/'frames.json').write_text(json.dumps(frames,indent=2)+'\n')
    report.update(cameras=True,storage_format='compact-v1',render_source='integrated PhysX body states',videos=manifest,
                  render_complete=count==len(states['time_s']),rendering=rendering_info(),
                  max_render_pose_error_m=max_position_error,max_render_rotation_error_rad=max_rotation_error)
    (episode/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('episode',type=Path)
    p.add_argument('--max-frames',type=int)
    args=p.parse_args()
    if args.max_frames is not None and args.max_frames<1: p.error('max-frames must be positive')
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'multi_gpu':False,'width':1280,'height':720,
                       'limit_cpu_threads':int(os.environ.get('PIPER_SIM_CPU_THREADS','4')),
                       'renderer':json.loads((args.episode/'report.json').read_text())['config'].get('rendering',{}).get('renderer','RayTracedLighting'),
                       'extra_args':['--/app/asyncRendering=false']})
    try:
        render(app,args.episode,args.max_frames)
    finally: app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__=='__main__': main()
