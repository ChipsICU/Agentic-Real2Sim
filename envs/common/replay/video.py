"""Render integrated replay states and synchronized source comparisons to MP4."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def render(app, episode, subframes=None, output=None, start=0, end=None):
    import cv2
    import h5py
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    from envs.common.scene import matrix
    from envs.common.playback import disable_physics
    from envs.common.rendering import configure_rendering, capture_state, rendering_info
    from robots.split_aloha.cameras import camera_path
    from robots.split_aloha.attachments import CableBindings
    from envs.peg_insertion.expert.videos import probe_video
    episode=episode.resolve();report=json.loads((episode/'report.json').read_text())
    if not report.get('simulation_driven'):
        raise ValueError('Only integrated simulation states may be exported')
    states=np.load(episode/'visual_states.npz');paths=states['link_paths'].tolist()
    total=len(states['time_s'])
    end=total if end is None else min(end,total)
    if not 0<=start<end:raise ValueError('Invalid render frame range')
    count=end-start
    folder=Path(output).resolve() if output is not None else episode/'videos'
    folder.mkdir(parents=True,exist_ok=True)
    destinations={name:folder/(name+'.mp4') for name in ('overview','source_comparison')}
    if any(path.exists() for path in destinations.values()):
        raise FileExistsError('Visualization already exists; choose a new output directory')
    omni.usd.get_context().open_stage(str(episode/'replay.usda'))
    stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage)
    options=dict(report['config'].get('rendering',{}))
    settings=configure_rendering(options,subframes=subframes)
    ops=[]
    for path in paths:
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        ops.append(xf.AddTransformOp(opSuffix='integratedVideo'))
    bindings=CableBindings(stage)
    products=[];annotators=[]
    for path,size in (('/World/Overview',(1280,720)),(camera_path(stage,'camera_f'),(640,480))):
        product=rep.create.render_product(path,size);annotator=rep.AnnotatorRegistry.get_annotator('rgb');annotator.attach(product)
        products.append(product);annotators.append(annotator)
    encoders={}
    for name,size in [('overview',(1280,720)),('source_comparison',(1280,520))]:
        encoders[name]=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-f','rawvideo',
            '-pix_fmt','rgb24','-s',f'{size[0]}x{size[1]}','-r',str(report['fps']),'-i','pipe:0',
            '-an','-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p','-threads','2',
            '-movflags','+faststart',str(destinations[name].with_suffix('.partial.mp4'))],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    validation=report.get('replay_validation',{})
    label='PASS' if report['status']=='SUCCESS' and validation.get('status')=='PASS' else 'FAIL / diagnostic'
    maximum_error=0.
    try:
        with h5py.File(report['source'],'r') as source:
            source_images=source['observations/images/cam_high']; source_count=len(source_images)
            for i in range(start,end):
                for op,pose in zip(ops,states['link_world'][i]):op.Set(Gf.Matrix4d(pose.T.tolist()))
                bindings.update()
                if report['task']=='peg_insertion':
                    from envs.peg_insertion.power_cable import update
                    update(stage)
                capture_state()
                if i%100==0 or i==start or i==end-1:
                    maximum_error=max(maximum_error,max(np.linalg.norm(matrix(stage,path)[:3,3]-pose[:3,3])
                        for path,pose in zip(paths,states['link_world'][i])))
                    if maximum_error>1e-6:raise RuntimeError('Rendered pose differs from the integrated state')
                overview=np.asarray(annotators[0].get_data())[...,:3].copy()
                simulated=np.asarray(annotators[1].get_data())[...,:3].copy()
                if overview.shape!=(720,1280,3) or simulated.shape!=(480,640,3):
                    raise RuntimeError('Incomplete renderer frame')
                if i==start:
                    cv2.imwrite(str(folder/'overview_first.png'),cv2.cvtColor(overview,cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(folder/'camera_f_first.png'),cv2.cvtColor(simulated,cv2.COLOR_RGB2BGR))
                frame=int(round(float(states['source_frame'][i])))
                raw=np.asarray(source_images[min(frame,len(source_images)-1)])
                # Uncompressed cam_high frames are RGB. OpenCV decodes compressed images as BGR.
                real=raw if raw.ndim==3 else cv2.cvtColor(cv2.imdecode(raw,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
                real=cv2.resize(real,(640,480))
                comparison=np.zeros((520,1280,3),dtype=np.uint8);comparison[:480,:640]=real;comparison[:480,640:]=simulated
                time=float(states['time_s'][i]);caption=f'{report["task"]} | source / integrated replay | t={time:.3f}s | {label}'
                cv2.putText(comparison,caption,(12,507),cv2.FONT_HERSHEY_SIMPLEX,.57,(230,230,230),1,cv2.LINE_AA)
                cv2.putText(overview,f'{report["task"]} | t={time:.3f}s | {label}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.6,(245,245,245),1,cv2.LINE_AA)
                encoders['overview'].stdin.write(np.ascontiguousarray(overview).tobytes())
                encoders['source_comparison'].stdin.write(comparison.tobytes())
                if (i-start)%100==0:print('REPLAY_VIDEO',i-start,'/',count,flush=True)
        for name,encoder in encoders.items():
            encoder.stdin.close();error=encoder.stderr.read().decode();code=encoder.wait()
            if code:raise RuntimeError(error)
            destinations[name].with_suffix('.partial.mp4').rename(destinations[name])
    finally:
        for encoder in encoders.values():
            if encoder.poll() is None:
                if not encoder.stdin.closed:encoder.stdin.close()
                encoder.wait()
        for ann,product in zip(annotators,products):ann.detach(product);product.destroy()
    videos={name:probe_video(path) for name,path in destinations.items()}
    # ffprobe is independent of the writer's frame counter.
    for value in videos.values():
        if int(value['nb_read_frames'])!=count:raise RuntimeError('Encoded video frame count mismatch')
    manifest=dict(render_source='Integrated PhysX states; no object trajectory replacement',frames=count,
        source_frames=source_count,
        validation=label,full_source_duration=start==0 and end==total and validation.get('checks',{}).get('full_source_duration',False),
        frame_range=[start,end],episode=str(episode),
        maximum_pose_error_m=float(maximum_error),videos=videos,subframes=rendering_info()['subframes'],
        rendering=rendering_info(),rendering_settings=settings,
        limitations='Sparse visual validation does not establish pixel-perfect reproduction.')
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('episode',type=Path)
    parser.add_argument('--subframes',type=int,help='Explicit diagnostic override; default uses offline quality')
    parser.add_argument('--output',type=Path,help='Separate video directory; existing videos are preserved')
    parser.add_argument('--start',type=int,default=0);parser.add_argument('--end',type=int)
    args=parser.parse_args()
    from envs.common.rendering import validate_subframes
    if args.subframes is not None:
        try:validate_subframes(args.subframes)
        except ValueError as error:parser.error(str(error))
    if args.start<0 or (args.end is not None and args.end<=args.start):parser.error('Invalid frame range')
    from isaacsim import SimulationApp
    options=json.loads((args.episode/'report.json').read_text())['config'].get('rendering',{})
    app=SimulationApp({'headless':True,'multi_gpu':False,'width':1280,'height':720,'limit_cpu_threads':4,
        'renderer':options.get('renderer','RayTracedLighting'),'extra_args':['--/app/asyncRendering=false']})
    try:render(app,args.episode,args.subframes,args.output,args.start,args.end)
    finally:app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__=='__main__':main()
