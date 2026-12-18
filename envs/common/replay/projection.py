"""Sparse image-space checks of integrated states against video annotations."""
import json
from pathlib import Path
import numpy as np


def image_matches(out, report):
    """Return only explicit annotations, never invent unlabelled object pixels."""
    if report['task']=='close_laptop':
        return report['config']['wrist_alignment']['observations'], 'lid and base features'
    if report['task']=='close_microwave':
        metadata=Path(report['config']['task'])/'metadata/camera_alignment.json'
        matches=json.loads(metadata.read_text())['wrist_alignment']['correspondences']
        from scipy.spatial.transform import Rotation
        # Annotation coordinates belong to the original asset registration.
        # Carry them with the object when fitting a different initial layout.
        reference = report['config']['replay'].get('annotation_object_pose',
            {'translation_m': [0., .15, .77], 'yaw_deg': 0.})
        cfg = report['config']['layout']
        old_r = Rotation.from_euler('z', reference['yaw_deg'], degrees=True).as_matrix()
        new_r = Rotation.from_euler('z', cfg['microwave_yaw_deg'], degrees=True).as_matrix()
        def world_points(row):
            local = (np.asarray(row['world_points'])-reference['translation_m']) @ old_r
            return local @ new_r.T + cfg['microwave_translation_m']
        return [dict(frame=int(frame),camera='cam_left_wrist',world_points=world_points(row),
                     image_points=row['image_points']) for frame,row in matches.items()], 'static control panel; door motion checked separately'
    if report['task']=='peg_insertion':
        metadata=json.loads((out/'layout_estimate.json').read_text())
        return [dict(frame=int(frame),camera='cam_high',tool_point=[0,0,.13503],
                     image_points=[[x,y]]) for frame,x,y in metadata['camera']['annotations']], 'distal tool landmarks; object motion checked separately'
    return [], 'no annotations'


def compare_images(out,report):
    from pxr import Usd,UsdGeom
    from envs.common.scene import matrix
    from robots.split_aloha.cameras import camera_path,read_intrinsics
    states=np.load(out/'visual_states.npz');paths=states['link_paths'].tolist()
    stage=Usd.Stage.Open(str(out/'scene.usda'))
    residuals=[];frames=[];invalid=0
    matches,scope=image_matches(out,report)
    for match in matches:
        frame=match['frame']
        if frame>=len(states['time_s']):continue
        left=match['camera']=='cam_left_wrist';arm='LeftArm' if left else 'RightArm'
        wrist=f'/World/Robot/Lift/{arm}/Piper/base_link/link1/link2/link3/link4/link5/link6'
        name={'cam_left_wrist':'camera_l','cam_right_wrist':'camera_r','cam_high':'camera_f'}[match['camera']]
        camera=camera_path(stage,name)
        if name=='camera_f':
            camera_pose=matrix(stage,camera)
        else:
            mount=np.linalg.inv(matrix(stage,wrist))@matrix(stage,camera)
            camera_pose=states['link_world'][frame,paths.index(wrist)]@mount
        if 'world_points' in match:
            world=np.asarray(match['world_points'])
        elif 'tool_point' in match:
            tool='/World/Robot/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6'
            pose=states['link_world'][frame,paths.index(tool)]
            world=np.asarray([match['tool_point']])@pose[:3,:3].T+pose[:3,3]
        else:
            body='/World/Objects/Laptop/'+('lid_hinge' if match['surface']=='lid_photo' else 'base')
            pose=states['link_world'][frame,paths.index(body)]
            points=np.asarray(match['local_points'])
            world=points@pose[:3,:3].T+pose[:3,3]
        local=(world-camera_pose[:3,3])@camera_pose[:3,:3]*[1,-1,-1]
        fx,fy,cx,cy=read_intrinsics(UsdGeom.Camera.Get(stage,camera))
        valid=local[:,2]>1e-6;invalid+=int((~valid).sum())
        pixels=local[valid,:2]/local[valid,2,None]*[fx,fy]+[cx,cy]
        residuals.extend(pixels-np.asarray(match['image_points'])[valid]);frames.append(frame)
    if not residuals:
        return dict(status='NOT_VALIDATED',reason='No visible annotated points in completed trajectory',
                    dense_video_agreement=False)
    errors=np.linalg.norm(residuals,axis=1)
    rmse=float(np.sqrt(np.mean(errors**2)));maximum=float(errors.max())
    return dict(status='PASS' if invalid==0 and rmse<=7 and maximum<=20 else 'FAIL',
        pixel_rmse=rmse,pixel_max_error=maximum,points=len(errors),invalid_points=invalid,
        source_frames=sorted(set(frames)),thresholds=dict(pixel_rmse=7.,pixel_max_error=20.),
        dense_video_agreement=False,
        scope='Sparse annotated feature reprojection using actual scene camera: '+scope)
