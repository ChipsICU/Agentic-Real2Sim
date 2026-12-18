"""Reference-conditioned joint policy; only robot actuators are commanded."""
import numpy as np


def joint_targets(qpos, names):
    qpos = np.asarray(qpos, dtype=float)
    if qpos.shape[-1] != 14 or not np.isfinite(qpos).all():
        raise ValueError('Expected finite 14-column ALOHA qpos')
    target = np.zeros(qpos.shape[:-1] + (len(names),))
    for side, offset in [('LeftArm', 0), ('RightArm', 7)]:
        for j in range(6):
            target[..., names.index(f'{side}_joint{j+1}')] = qpos[..., offset+j]
        target[..., names.index(f'{side}_joint7')] = qpos[..., offset+6] / 2
        target[..., names.index(f'{side}_joint8')] = -qpos[..., offset+6] / 2
    return target


class RecordedPolicy:
    """Source-timed robot commands used exclusively by replay."""
    def __init__(self, targets, fps, max_error, mode='replay'):
        if mode != 'replay':
            raise ValueError('RecordedPolicy is only valid for replay')
        self.targets = np.asarray(targets)
        self.fps, self.max_error, self.mode = fps, max_error, mode
        self.frame = 0.

    def command(self, measured, dt):
        lo = min(int(self.frame), len(self.targets)-1)
        hi = min(lo+1, len(self.targets)-1)
        target = self.targets[lo] + (self.frame-lo)*(self.targets[hi]-self.targets[lo])
        if self.mode == 'replay' or np.max(np.abs(target-measured)) <= self.max_error:
            self.frame = min(len(self.targets)-1, self.frame + dt*self.fps)
        return target

# Compatibility for older replay clients. Expert mode is deliberately rejected.
ReferenceExpert = RecordedPolicy
