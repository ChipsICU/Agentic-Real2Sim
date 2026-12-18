"""Source-timed multiview RGB and plain side-by-side comparisons."""
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np


def video_writer(path, size, fps, crf):
    return subprocess.Popen(['ffmpeg','-y','-v','error','-threads','2','-f','rawvideo',
        '-pix_fmt','rgb24','-s',f'{size[0]}x{size[1]}','-r',str(fps),'-i','-',
        '-an','-c:v','libx264','-threads','2','-preset','fast','-crf',str(crf),
        '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)


def render(output, app, frames=None):
    import cv2
    import h5py
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom,Gf
    from envs.common.rendering import configure_rendering,capture_state,rendering_info
    from envs.common.playback import disable_physics
    from robots.split_aloha.attachments import CableBindings
    from robots.split_aloha.cameras import camera_path
    from .scene import LID
    from .config import render_signature
    output=Path(output);report=json.loads((output/'report.json').read_text());cfg=report['config']
    states=np.load(output/'visual_states.npz');indices=frames or list(range(report['frames']))
    if min(indices)<0 or max(indices)>=report['frames']:raise ValueError('Invalid frame')
    quality=cfg['export_quality'];scale=quality['supersample'];subframes=None
    omni.usd.get_context().open_stage(str(output/'replay.usda'));stage=omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer());settings=configure_rendering(cfg['rendering']);subframes=rendering_info()['subframes']
    disable_physics(stage)
    ops=[]
    for path in states['link_paths']:
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(str(path)));xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        ops.append(xf.AddTransformOp(opSuffix='render'))
    lid=stage.GetPrimAtPath(LID).GetAttribute('xformOp:rotateX');bindings=CableBindings(stage)
    cameras={'front':(camera_path(stage,'camera_f'),(640,480)),
             'third_person':('/World/Overview',(1280,720)),
             'left_wrist':(camera_path(stage,'camera_l'),(640,480)),
             'right_wrist':(camera_path(stage,'camera_r'),(640,480))}
    captures={}
    for name,(path,size) in cameras.items():
        product=rep.create.render_product(path,tuple(round(x*scale) for x in size))
        ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach(product);captures[name]=(ann,product)
    for _ in range(8):app.update()
    writers={};complete=False;preview=output/'preview';preview.mkdir(exist_ok=True)
    names={**{k:v[1] for k,v in cameras.items()},'front_comparison':(1280,480),
           'left_comparison':(1280,480),'right_comparison':(1280,480)}
    if frames is None:
        writers={name:video_writer(output/(name+'.partial.mp4'),size,report['fps'],quality['crf']) for name,size in names.items()}
    try:
        with h5py.File(report['source']) as source:
            for j,frame in enumerate(indices):
                for op,pose in zip(ops,states['link_world'][frame]):op.Set(Gf.Matrix4d(pose.T.tolist()))
                if not report.get('simulation_driven'):
                    a=-float(states['lid_angle_deg'][frame]);lid.Set(a);lid.Set(a,0)
                bindings.update();capture_state()
                images={}
                for name,(ann,_) in captures.items():
                    raw=np.asarray(ann.get_data());size=cameras[name][1]
                    if raw.ndim!=3 or raw.shape[1]!=round(size[0]*scale):raise RuntimeError('Missing RGB')
                    images[name]=cv2.resize(raw[...,:3],size,interpolation=cv2.INTER_AREA)
                for name,real,sim in [('front_comparison','cam_high','front'),('left_comparison','cam_left_wrist','left_wrist'),('right_comparison','cam_right_wrist','right_wrist')]:
                    source_frame=int(round(states['source_frame'][frame]))
                    images[name]=np.concatenate([source['observations/images/'+real][source_frame],images[sim]],axis=1)
                for name,writer in writers.items():writer.stdin.write(images[name].tobytes())
                if frames is not None or frame in [0,200,280,320,380,499]:
                    for name in ['front_comparison','third_person',cfg['episode']+'_comparison']:
                        cv2.imwrite(str(preview/f'{name}_{frame:04d}.jpg'),cv2.cvtColor(images[name],cv2.COLOR_RGB2BGR))
                if j%25==0:print('RENDER',cfg['episode'],j,'/',len(indices),flush=True)
        complete=True
    finally:
        for writer in writers.values():writer.stdin.close()
        codes=[writer.wait() for writer in writers.values()]
        for ann,product in captures.values():ann.detach(product);product.destroy()
    if any(codes) or not complete:raise RuntimeError('Video render incomplete')
    if writers:
        for name in writers:(output/(name+'.partial.mp4')).replace(output/(name+'.mp4'))
    result={'frames':indices,'fps':report['fps'],'subframes':subframes,'supersample':scale,'crf':quality['crf'],
            'render_sizes':{n:[round(x*scale) for x in size] for n,(_,size) in cameras.items()},
            'camera_paths':{n:p for n,(p,_) in cameras.items()},'text_overlay':False,
            'rendering_settings':settings,'source_sha256':report['source_sha256'],
            'task_config_sha256':report['task_config_sha256'],
            'render_inputs_sha256':render_signature(cfg),
            'videos':{n:hashlib.sha256((output/(n+'.mp4')).read_bytes()).hexdigest() for n in writers}}
    (output/('preview_report.json' if frames else 'render_report.json')).write_text(json.dumps(result,indent=2)+'\n')
