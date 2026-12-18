"""Align the external recording without altering the demonstration timeline."""
import json,hashlib,subprocess
from pathlib import Path
import numpy as np
from .render import video_writer


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,nb_frames,avg_frame_rate,duration','-of','json',str(path)],text=True))['streams'][0]


def compare(output):
    output=Path(output);report=json.loads((output/'report.json').read_text());cfg=report['config'];align=cfg['third_alignment']
    source=(Path(cfg['_source_config']).parent/cfg['reference_video']).resolve()
    real_info=probe(source);count=report['frames'];offset=align['offset_frames']
    real_count=int(real_info['nb_frames']);mapping=np.arange(count)+offset
    valid=(mapping>=0)&(mapping<real_count)
    rotation='transpose=2,' if align['reference_rotation']=='counterclockwise_90' else ''
    readers=[subprocess.Popen(['ffmpeg','-v','error','-i',str(path),'-vf',filt+'scale=1280:720','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
             for path,filt in [(source,rotation),(output/'third_person.mp4','')]]
    writer=video_writer(output/'third_comparison.partial.mp4',(2560,720),report['fps'],cfg['export_quality']['crf'])
    complete=False
    try:
        # Skip source leading frames; missing reference tail is explicitly black.
        if offset>0:
            for _ in range(offset):
                if len(readers[0].stdout.read(1280*720*3))!=1280*720*3:raise RuntimeError('Truncated reference')
        for i in range(count):
            raw=readers[1].stdout.read(1280*720*3)
            if len(raw)!=1280*720*3:raise RuntimeError('Truncated simulation')
            sim=np.frombuffer(raw,np.uint8).reshape(720,1280,3)
            if valid[i]:
                raw=readers[0].stdout.read(1280*720*3)
                if len(raw)!=1280*720*3:raise RuntimeError('Truncated reference')
                real=np.frombuffer(raw,np.uint8).reshape(720,1280,3)
            else:real=np.zeros_like(sim)
            writer.stdin.write(np.concatenate([real,sim],axis=1).tobytes())
        complete=True
    finally:
        writer.stdin.close();code=writer.wait()
        for reader in readers:
            reader.stdout.close()
            if reader.poll() is None:reader.terminate()
            reader.wait()
    if code or not complete:raise RuntimeError('Comparison failed')
    (output/'third_comparison.partial.mp4').replace(output/'third_comparison.mp4')
    np.savez_compressed(output/'third_view_mapping.npz',simulation_frame=np.arange(count),reference_frame=mapping,
                        reference_available=valid,time_s=np.arange(count)/report['fps'])
    result={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'frames':count,'fps':report['fps'],'offset_frames':offset,'reference_valid_frames':int(valid.sum()),
            'unavailable_reference_frames':np.flatnonzero(~valid).tolist(),
            'missing_reference_display':'Black left panel; no repeated or fabricated reference frames',
            'text_overlay':False,'alignment':align,'camera_motion_tracked':False,
            'video':probe(output/'third_comparison.mp4')}
    (output/'third_comparison_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('THIRD_COMPARISON_OK',cfg['episode'],flush=True)
