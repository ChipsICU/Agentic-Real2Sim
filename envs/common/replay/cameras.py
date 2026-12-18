"""Fixed, task-local camera registration for physically integrated replays."""
import numpy as np
from scipy.spatial.transform import Rotation


def apply_cameras(stage, cfg):
    from envs.common.scene import matrix, transform
    from robots.split_aloha.cameras import camera_path, rig_paths
    for name, calibration in cfg.get('replay', {}).get('camera_registration', {}).items():
        path = camera_path(stage, name)
        if 'world_from_opencv_camera' in calibration:
            pose = np.asarray(calibration['world_from_opencv_camera']) @ np.diag([1.,-1.,-1.,1.])
        else:
            wrist = calibration['parent_link']
            pose = matrix(stage, wrist) @ np.asarray(calibration['parent_from_usd_camera'])
        # Move the rigid RGB-D rig, preserving its calibrated internal baseline.
        adjust = rig_paths(stage)[name]+'/Adjust'
        color_from_adjust = np.linalg.inv(matrix(stage,adjust)) @ matrix(stage,path)
        desired = pose @ np.linalg.inv(color_from_adjust)
        parent = str(stage.GetPrimAtPath(adjust).GetParent().GetPath())
        transform(stage, adjust, np.linalg.inv(matrix(stage,parent)) @ desired)


def fit_microwave_wrist(stage, cfg, paths, poses, out):
    """Estimate one fixed mount transform; reserve final frame as a check."""
    if not cfg.get('replay', {}).get('fit_wrist_camera', False):
        return
    from scipy.optimize import least_squares
    from envs.common.scene import matrix
    from robots.split_aloha.cameras import camera_path, read_intrinsics
    from pxr import UsdGeom
    from .projection import image_matches
    from .observations import write_json
    matches,_ = image_matches(out, {'task':'close_microwave','config':cfg})
    wrist='/World/Robot/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6'
    camera=camera_path(stage,'camera_l'); intrinsics=np.array(read_intrinsics(UsdGeom.Camera.Get(stage,camera)))
    mount=np.linalg.inv(matrix(stage,wrist)) @ matrix(stage,camera)
    index=paths.index(wrist)
    def candidate(x):
        delta=np.eye(4);delta[:3,:3]=Rotation.from_rotvec(x[3:]).as_matrix();delta[:3,3]=x[:3]
        return delta@mount
    held=max(row['frame'] for row in matches)
    def residual(x, held_out=False):
        result=[]
        for row in matches:
            if (row['frame']==held) != held_out:
                continue
            pose=poses[row['frame'],index]@candidate(x)
            local=(np.asarray(row['world_points'])-pose[:3,3])@pose[:3,:3]*[1,-1,-1]
            pixels=local[:,:2]/local[:,2,None]*intrinsics[:2]+intrinsics[2:]
            result.extend((pixels-np.asarray(row['image_points'])).ravel())
        return np.asarray(result)
    bound=np.r_[np.full(3,.035),np.full(3,np.deg2rad(12.))]
    fit=least_squares(residual,np.zeros(6),bounds=(-bound,bound),loss='soft_l1',f_scale=3.)
    cfg['replay'].setdefault('camera_registration',{})['camera_l']=dict(
        parent_link=wrist,parent_from_usd_camera=candidate(fit.x).tolist())
    write_json(out/'camera_calibration.json',dict(method='One fixed wrist-camera mount; last annotated frame held out',
        fitted_translation_m=fit.x[:3],fitted_rotation_rad=fit.x[3:],
        train_pixel_rmse=float(np.sqrt(np.mean(residual(fit.x)**2))),
        held_out_frame=held,held_out_pixel_rmse=float(np.sqrt(np.mean(residual(fit.x,True)**2)))))
    apply_cameras(stage,cfg)


def fit_laptop_wrist(stage, cfg, paths, poses, angles, out):
    """Fit one rigid camera mount from annotated lid/base features and source FK."""
    if not cfg.get('replay',{}).get('fit_wrist_camera',False):
        return
    from scipy.optimize import least_squares
    from pxr import UsdGeom
    from envs.common.scene import matrix
    from envs.close_laptop.contact import lid_frame
    from robots.split_aloha.cameras import camera_path,read_intrinsics
    from .observations import write_json
    side='LeftArm' if cfg['episode']=='left' else 'RightArm'
    name='camera_l' if cfg['episode']=='left' else 'camera_r'
    wrist=f'/World/Robot/Lift/{side}/Piper/base_link/link1/link2/link3/link4/link5/link6'
    camera=camera_path(stage,name);index=paths.index(wrist)
    intrinsics=np.asarray(read_intrinsics(UsdGeom.Camera.Get(stage,camera)))
    mount=np.linalg.inv(matrix(stage,wrist))@matrix(stage,camera)
    base=matrix(stage,'/World/Objects/Laptop/base')
    matches=cfg['wrist_alignment']['observations'];held=max(row['frame'] for row in matches)
    def candidate(x):
        delta=np.eye(4);delta[:3,:3]=Rotation.from_rotvec(x[3:]).as_matrix();delta[:3,3]=x[:3]
        return delta@mount
    def residual(x,held_out=False):
        result=[]
        for row in matches:
            if (row['frame']==held)!=held_out:continue
            points=np.asarray(row['local_points'])
            if row['surface']=='lid_photo':
                rot,origin=lid_frame(cfg,np.rad2deg(angles[row['frame']]))
                world=points@rot.T+origin
            else:
                world=points@base[:3,:3].T+base[:3,3]
            pose=poses[row['frame'],index]@candidate(x)
            local=(world-pose[:3,3])@pose[:3,:3]*[1,-1,-1]
            pixels=local[:,:2]/local[:,2,None]*intrinsics[:2]+intrinsics[2:]
            result.extend((pixels-row['image_points']).ravel())
        return np.asarray(result)
    bound=np.r_[np.full(3,.035),np.full(3,np.deg2rad(12.))]
    fit=least_squares(residual,np.zeros(6),bounds=(-bound,bound),loss='soft_l1',f_scale=3.)
    cfg['replay'].setdefault('camera_registration',{})[name]=dict(
        parent_link=wrist,parent_from_usd_camera=candidate(fit.x).tolist())
    write_json(out/'camera_calibration.json',dict(method='Fixed wrist mount from source FK and video annotations; final frame held out',
        fitted_translation_m=fit.x[:3],fitted_rotation_rad=fit.x[3:],
        train_pixel_rmse=float(np.sqrt(np.mean(residual(fit.x)**2))),held_out_frame=held,
        held_out_pixel_rmse=float(np.sqrt(np.mean(residual(fit.x,True)**2)))))
    apply_cameras(stage,cfg)
