"""Render synchronized comparison and third-person videos with a force timeline."""
import argparse
import json
from pathlib import Path
import subprocess
from ..paths import recorded_path


def run(app,args):
    import cv2
    import h5py
    import numpy as np
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom,Gf
    from scipy.spatial.transform import Rotation
    from envs.common.rendering import configure_rendering,capture_state,rendering_info
    from envs.common.playback import disable_physics
    from robots.split_aloha.attachments import CableBindings

    episode=args.episode.resolve()
    report=json.loads((episode/'report.json').read_text())
    recording=np.load(episode/'reconstruction.npz')
    visual=np.load(episode/'visual_states.npz')
    omni.usd.get_context().open_stage(str(episode/'replay.usda'))
    stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage)
    rendering=configure_rendering(report.get('config',{}).get('rendering',{}),subframes=args.subframes)
    args.subframes=rendering_info()['subframes']
    paths=visual['link_paths'].tolist()+['/World/Task/Plug'];ops={}
    for path in paths:
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        ops[path]=xf.AddTransformOp(opSuffix='renderPose')
    bindings=CableBindings(stage)
    output_sizes=[(640,480),(1280,720)]
    render_sizes=[(round(w*args.supersample),round(h*args.supersample)) for w,h in output_sizes]
    products=[rep.create.render_product(camera,size) for camera,size in
              zip(['/World/RecordedCamera','/World/Overview'],render_sizes)]
    annotators=[]
    for product in products:
        rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product);annotators.append(rgb)
    indices=[int(x) for x in args.frames.split(',')] if args.frames else list(range(0,len(recording['time_s']),args.stride))
    if not indices or min(indices)<0 or max(indices)>=len(recording['time_s']):
        raise ValueError('Render frame index out of bounds')
    writers=[];pending_videos=[]
    if not args.frames:
        for name,size in [('comparison.mp4','1280x660'),('third_person.mp4','1280x900')]:
            pending=episode/(Path(name).stem+'.partial.mp4')
            pending_videos.append((pending,episode/name))
            writers.append(subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo',
                '-pixel_format','rgb24','-video_size',size,'-framerate',str(report['fps']/args.stride),
                '-i','-','-an','-c:v','libx264','-preset','slow','-crf','16','-pix_fmt','yuv420p',str(pending)],stdin=subprocess.PIPE))
    stills=episode/'preview';stills.mkdir(exist_ok=True);captured=[]
    wrench=np.load(episode/'end_effector_wrench.npz')
    force_xyz=wrench['force_world_n'];force=force_xyz[:,2];times=recording['time_s']
    def panel(width,i):
        image=np.full((180,width,3),18,np.uint8)
        when=float(times[i]);f=float(force[i])
        fx,fy,fz=force_xyz[i]
        cv2.putText(image,f't={when:.2f} s | Force ON tool: Fx={fx:+.2f}  Fy={fy:+.2f}  Fz={fz:+.2f} N',
                    (18,25),0,.58,(238,238,238),1,cv2.LINE_AA)
        cv2.putText(image,'World +Z upward | 60 g plug: gravity + inertia | Supplied press peak +41.7 N',
                    (18,48),0,.43,(238,191,105),1,cv2.LINE_AA)
        left,right,top,bottom=55,width-25,63,135
        xx=left+times/50*(right-left)
        to_y=lambda force:bottom-(force+2)/47*(bottom-top)
        yy=to_y(force)
        start,end=np.asarray(report['contact']['press_window_frames'])/report['fps']
        cv2.rectangle(image,(int(left+start/50*(right-left)),top),(int(left+end/50*(right-left)),bottom),(30,45,57),-1)
        zero_y=int(to_y(0));cv2.line(image,(left,zero_y),(right,zero_y),(120,120,120),1)
        peak_y=int(to_y(41.7));cv2.line(image,(left,peak_y),(right,peak_y),(140,75,65),1)
        for j,color in enumerate([(65,195,115),(235,165,50),(75,178,245)]):
            pts=np.stack([xx,to_y(force_xyz[:,j])],axis=1).round().astype(np.int32)
            cv2.polylines(image,[pts],False,color,2 if j==2 else 1,cv2.LINE_AA)
        cursor=int(xx[i]);cv2.line(image,(cursor,top),(cursor,bottom),(255,230,100),1)
        cv2.circle(image,(cursor,int(yy[i])),3,(255,230,100),-1)
        for s in range(0,51,10):
            x=int(left+s/50*(right-left));cv2.putText(image,str(s)+' s',(x-10,151),0,.36,(190,190,190),1,cv2.LINE_AA)
        cv2.putText(image,'0 N',(5,zero_y),0,.35,(190,190,190),1,cv2.LINE_AA)
        cv2.putText(image,'41.7',(5,peak_y+4),0,.35,(190,190,190),1,cv2.LINE_AA)
        cv2.putText(image,'Signed model estimate. Cable tension, gripping force and unmodeled contact are not reconstructed.',
                    (18,173),0,.40,(175,175,175),1,cv2.LINE_AA)
        return image
    try:
        with h5py.File(recorded_path(report['source']),'r') as source:
            for count,i in enumerate(indices):
                matrices=list(visual['link_world'][i])+[visual['plug_world'][i]]
                for path,T in zip(paths,matrices):ops[path].Set(Gf.Matrix4d(T.T.tolist()))
                raw=np.concatenate([visual['link_world'][i,:,:3,3],
                    Rotation.from_matrix(visual['link_world'][i,:,:3,:3]).as_quat()],axis=1)
                bindings.update(paths[:-1],raw);capture_state()
                images=[cv2.resize(np.asarray(rgb.get_data())[...,:3],size,interpolation=cv2.INTER_AREA)
                        for rgb,size in zip(annotators,output_sizes)]
                if images[0].shape!=(480,640,3) or images[1].shape!=(720,1280,3):raise RuntimeError('Missing RGB')
                real=source['observations/images/cam_high'][i]
                canvas=np.concatenate([np.concatenate([real,images[0]],axis=1),panel(1280,i)],axis=0)
                third=np.concatenate([images[1],panel(1280,i)],axis=0)
                for im,text,position in [(canvas,'Recorded cam_high',(12,22)),
                    (canvas,'Isaac | contact-constrained reconstruction',(650,22)),
                    (third,'Third-person | contact-constrained reconstruction',(15,25))]:
                    cv2.putText(im,text,position,0,.49,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(im,text,position,0,.49,(255,255,255),1,cv2.LINE_AA)
                if writers:
                    writers[0].stdin.write(canvas.tobytes());writers[1].stdin.write(third.tobytes())
                if args.frames or i in [0,350,550,800,840,950,990,1031,1100]:
                    cv2.imwrite(str(stills/f'frame_{i:04d}.jpg'),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(stills/f'third_{i:04d}.jpg'),cv2.cvtColor(third,cv2.COLOR_RGB2BGR))
                captured.append(i)
                if count%50==0:print(f'RENDER {count}/{len(indices)} frame={i}',flush=True)
    finally:
        for writer in writers:
            writer.stdin.close();code=writer.wait()
            if code:raise RuntimeError(f'ffmpeg failed: {code}')
        for rgb,product in zip(annotators,products):rgb.detach(product);product.destroy()
    for pending,destination in pending_videos:pending.replace(destination)
    (episode/('preview_report.json' if args.frames else 'render_report.json')).write_text(json.dumps(dict(frames=captured,
        fps=report['fps']/args.stride,subframes=args.subframes,cameras=['/World/RecordedCamera','/World/Overview'],
        supersample=args.supersample,render_sizes=render_sizes,render_settings=rendering,
        tabletop_texture=str(stage.GetPrimAtPath('/World/Lab/Materials/table/diffuseColor').GetAttribute('inputs:file').Get().resolvedPath),
        table_world_from_local=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath('/World/Objects/Table')).ComputeLocalToWorldTransform(0)).T.tolist(),
        third_person_world_from_usd_camera=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath('/World/Overview')).ComputeLocalToWorldTransform(0)).tolist(),
        third_person_optics=dict(focal_length_mm=UsdGeom.Camera(stage.GetPrimAtPath('/World/Overview')).GetFocalLengthAttr().Get(),
            horizontal_aperture_mm=UsdGeom.Camera(stage.GetPrimAtPath('/World/Overview')).GetHorizontalApertureAttr().Get(),
            vertical_aperture_mm=UsdGeom.Camera(stage.GetPrimAtPath('/World/Overview')).GetVerticalApertureAttr().Get()),
        original_images='unmodified source cam_high below video title overlay',mode='contact-constrained kinematic reconstruction',
        videos=['comparison.mp4','third_person.mp4'] if writers else []),indent=2)+'\n')
    print('RENDER DONE',len(captured),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path)
    p.add_argument('--stride',type=int,default=1);p.add_argument('--frames');p.add_argument('--subframes',type=int)
    p.add_argument('--supersample',type=float,default=1.5)
    p.add_argument('--reference',action='store_true',help='Render the legacy kinematic reference explicitly')
    args=p.parse_args()
    if args.stride<1 or (args.subframes is not None and not 1<=args.subframes<=256) or args.supersample<1:p.error('Positive stride/subframes; supersample >= 1 required')
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'width':1280,'height':660,'multi_gpu':False})
    try:
        if args.reference:
            run(app,args)
        else:
            from envs.common.expert.render import render
            target=args.episode/'dynamic'
            if not (target/'trajectory.npz').exists():
                raise ValueError('Run real_replay.scene first to create dynamic/; --reference selects the old geometric animation')
            render(app,target,subframes=args.subframes)
    finally:app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__=='__main__':main()
