"""Scene-state hinge expert. No demonstration, source clock or object commands."""
import numpy as np
from scipy.spatial.transform import Rotation


class HingeExpert:
    def __init__(self, cfg, ik, names, initial, origin, axis, root_rotation, finger_vertices=None):
        self.cfg, self.ik = cfg, ik
        self.ids = [names.index(f'{cfg["expert_arm"]}_joint{i}') for i in range(1, 7)]
        self.commanded = initial.copy()
        self.origin, self.axis = np.asarray(origin), np.asarray(axis)
        self.root_rotation = root_rotation
        self.finger_vertices = finger_vertices
        self.laptop = cfg['task_name'] == 'close_laptop'
        self.phase, self.elapsed, self.phase_time = 'contact', 0., 0.
        self.closed_time = 0.
        self.done = False
        self.start = ik.fk(initial[self.ids], [0, 0, .13503])
        self.next_update = 0.
        self.target_angle = None
        self.approach_clearance = .035 if cfg['expert_arm']=='RightArm' and self.laptop else .06
        angle=np.deg2rad(cfg['lid' if self.laptop else 'door']['initial_deg'])
        p,R=self.pose(angle,self.approach_clearance)
        ready=self.solve(p,R)
        initial[self.ids]=ready
        self.commanded[self.ids]=ready

    def solve(self,p,R):
        if self.finger_vertices is not None:
            return self.ik.solve_surface(p,R,self.finger_vertices)
        return self.ik.solve_position(p,R,[0,0,.13503])

    def pose(self, angle, clearance):
        # Contact on the exterior: positive opening normal, away from the cavity.
        if self.laptop:
            side = -.07 if self.cfg['expert_arm'] == 'LeftArm' else .14
            local = np.array([side, -.195, .0047 + clearance])
            rotation = self.root_rotation @ Rotation.from_rotvec(np.array([-angle,0,0])).as_matrix()
            normal = rotation[:,2]
            tangent = rotation[:,0]
        else:
            local = np.array([.28, -.0176-clearance, .14])
            rotation = self.root_rotation @ Rotation.from_rotvec(np.array([0,0,-angle])).as_matrix()
            normal = -rotation[:,1]
            tangent = rotation[:,2]
        position = self.origin + rotation @ local
        # Tool +Z points into the surface; closed fingers span the tangent.
        z = -normal; x = tangent; y = np.cross(z,x)
        return position, np.column_stack([x,y,z])

    def command(self, measured, angle, speed, force, latched, dt):
        self.elapsed += dt; self.phase_time += dt
        closed = abs(angle)<np.deg2rad(1.) and abs(speed)<np.deg2rad(5.) and (self.laptop or latched)
        self.closed_time = self.closed_time+dt if closed else 0.
        if closed and self.phase not in ('withdraw','settle'):
            self.phase='withdraw'; self.phase_time=0.
            # Release drive compression immediately at the hard stop. The
            # subsequent retreat is generated from the observed hinge pose.
            self.commanded[self.ids]=measured[self.ids]
            self.next_update=0.
        if self.phase=='withdraw' and self.phase_time>2.:
            self.phase='settle'; self.phase_time=0.
        if self.phase=='settle' and self.phase_time>1.:
            self.done=True
        if closed and self.phase=='close':
            self.target_angle=angle
        if self.elapsed < self.next_update or self.phase=='settle':
            return self.commanded.copy()
        self.next_update=self.elapsed+1/self.cfg['control_hz']
        if self.phase=='contact':
            p,R=self.pose(angle, self.approach_clearance*(1-min(self.phase_time/4.,1.))-.0003)
            if self.phase_time>=4.:
                self.phase='close'; self.phase_time=0.; self.target_angle=angle
        elif self.phase=='close':
            # Bounded angular lead and contact force prevent outrunning the object.
            rate=(.20 if angle>np.deg2rad(12) else .035) if self.laptop else (.18 if angle>np.deg2rad(12) else .035)
            lead=.04 if angle>np.deg2rad(12) else .008
            if np.linalg.norm(force)<35.:
                self.target_angle=max(angle-lead, self.target_angle-rate/self.cfg['control_hz'])
            else:
                self.target_angle=max(self.target_angle,angle-.01)
            self.target_angle=max(0.,self.target_angle)
            compression = -.0003 if self.laptop else -.0015
            p,R=self.pose(self.target_angle, .002 if np.linalg.norm(force)>50. else compression)
        else:
            p,R=self.pose(angle, .004+.10*min(self.phase_time/2.,1.))
        solved=self.solve(p,R)
        # Velocity-bounded actuator commands, not instantaneous joint state edits.
        step=.8/self.cfg['control_hz']
        self.commanded[self.ids]+=np.clip(solved-self.commanded[self.ids],-step,step)
        self.commanded[self.ids]=np.clip(self.commanded[self.ids],measured[self.ids]-.2,measured[self.ids]+.2)
        return self.commanded.copy()


def run_episode(app, cfg, out, **kwargs):
    from .runtime import run_episode as rollout
    return rollout(app,cfg,out,mode='expert',**{k:v for k,v in kwargs.items() if k!='mode'})
