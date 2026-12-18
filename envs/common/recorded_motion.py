"""Forward kinematics of the shared PiPER model for ALOHA recordings."""
import numpy as np
from robots.split_aloha.paths import PIPER_XML


def body_poses(qpos):
    import mujoco as mj
    qpos = np.asarray(qpos)
    if qpos.ndim != 2 or qpos.shape[1] != 7 or not np.isfinite(qpos).all():
        raise ValueError('Expected finite (frames, 7) arm samples')
    model = mj.MjModel.from_xml_path(str(PIPER_XML))
    data = mj.MjData(model)
    poses = np.tile(np.eye(4), (len(qpos), model.nbody, 1, 1))
    for i, q in enumerate(qpos):
        data.qpos[:] = np.r_[q[:6], q[6] / 2, -q[6] / 2]
        mj.mj_forward(model, data)
        poses[i, :, :3, :3] = data.xmat.reshape(-1, 3, 3)
        poses[i, :, :3, 3] = data.xpos
    return [model.body(i).name for i in range(model.nbody)], poses


def arm_link_paths(side, names):
    prefix = f'/World/Robot/Lift/{side}/Piper/base_link'
    paths = []
    for name in names[1:]:
        path = prefix
        if name != 'base_link':
            end = int(name.removeprefix('link'))
            path += ''.join(f'/link{j}' for j in range(1, min(end, 6) + 1))
            if end > 6:
                path += f'/link{end}'
        paths.append(path)
    return paths


def world_poses(stage, qpos):
    from envs.common.scene import matrix
    paths, poses = [], []
    for side, qs in [('LeftArm', qpos[:, :7]), ('RightArm', qpos[:, 7:])]:
        names, local = body_poses(qs)
        arm_paths = arm_link_paths(side, names)
        base = matrix(stage, arm_paths[0])
        paths.extend(arm_paths)
        poses.append(base @ local[:, 1:])
    return paths, np.concatenate(poses, axis=1)


def author_frame(stage, paths, poses):
    from envs.common.scene import transform
    for path, pose in zip(paths, poses):
        transform(stage, path, pose, reset=True)
