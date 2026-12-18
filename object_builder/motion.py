"""Offline video integrity and temporal diagnostics. No simulator imports."""
def encode_video(root, frames, name, fps):
    import json, shutil, subprocess
    from PIL import Image
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ValueError('ffmpeg and ffprobe are required for full video validation')
    with Image.open(root/frames[0]) as image:w,h=image.size
    process=subprocess.Popen([ffmpeg,'-y','-v','error','-f','rawvideo','-pixel_format','rgb24',
        '-video_size',f'{w}x{h}','-framerate',str(fps),'-i','-','-an','-c:v','libx264',
        '-crf','19','-pix_fmt','yuv420p',str(root/name)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for path in frames:
            image=Image.open(root/path).convert('RGB')
            if image.size!=(w,h):raise ValueError('inconsistent video frame')
            process.stdin.write(image.tobytes())
        process.stdin.close()
        error=process.stderr.read().decode();code=process.wait(timeout=120)
        if code:raise ValueError('video encoder failed: '+error[-1000:])
    finally:
        if process.poll() is None:process.kill();process.wait()
        process.stderr.close()
    probe=subprocess.run([ffprobe,'-v','error','-count_frames','-select_streams','v:0',
        '-show_entries','stream=nb_read_frames','-of','json',str(root/name)],capture_output=True,text=True,check=True)
    count=int(json.loads(probe.stdout)['streams'][0]['nb_read_frames'])
    if count!=len(frames):raise ValueError('encoded video failed full decode')
    return {'video':name,'frames':count,'fps':fps,'decoded_complete':True}


def temporal_metrics(images, rois):
    import numpy as np
    from PIL import Image
    means=[];previous=None;deltas=[]
    for file,roi in zip(images,rois):
        im=np.asarray(Image.open(file).convert('L'))
        x0,y0,x1,y1=roi
        region=im[max(0,y0):min(im.shape[0],y1),max(0,x0):min(im.shape[1],x1)]
        if region.size==0:raise ValueError('tracked motion region outside camera')
        value=float(region.mean());means.append(value)
        if previous is not None:deltas.append(abs(value-previous))
        previous=value
    maximum=max(deltas,default=0.)
    return {'mean_luminance':means,'max_adjacent_luminance_change':maximum,
            'p95_adjacent_change':float(np.percentile(deltas,95)) if deltas else 0.,
            'quality':'SUSPECT_FLICKER' if maximum>25 else 'REQUIRES_VISUAL_REVIEW',
            'scope':'Diagnostic only; normal moving highlights can change brightness. Critic must inspect frames.'}
