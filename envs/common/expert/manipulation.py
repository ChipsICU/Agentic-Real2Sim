"""State-feedback grasp policies. Output consists exclusively of robot targets."""
import numpy as np
from scipy.spatial.transform import Rotation


class ManipulationExpert:
    def __init__(self, cfg, ik, names, initial, frame):
        self.cfg, self.ik, self.frame = cfg, ik, np.asarray(frame)
        self.ids = [names.index(f"{cfg['expert_arm']}_joint{i}") for i in range(1, 9)]
        self.target = initial.copy()
        self.phase = 'approach'; self.elapsed = 0.; self.held = 0.; self.done = False
        self.opened = False; self.contact_seen = False; self.grasp_contacts = False
        self.object_to_tool = None; self.lift_goal = None; self.correction = np.zeros(3); self.rotation_correction = np.zeros(3)
        self.grasp_point = None; self.command_position = None; self.last_solve = -1.
        self.time = 0.; self.failed_reason = None
        self.drawer = cfg['task_name'] == 'toolbox'
        self.offset = np.array([0., 0., .13 if self.drawer else .13])
        self.local_grasp = np.array([.05, -.101, .034]) if self.drawer else np.array([0., 0., -.05])
        if self.drawer:
            s = np.sqrt(.5)
            z = np.array([-s, -.5, -.5]); y = np.array([0., -s, s])
            local_rotation = np.column_stack([np.cross(y, z), y, z])
            self.rotation = self.frame[:3,:3] @ local_rotation
        else:
            self.rotation = np.array([[0.,1,0],[1,0,0],[0,0,-1]])
        self.approach_offset = self.frame[:3,:3] @ np.array([0.,-.08,.04]) if self.drawer else -self.rotation[:,2]*.10
        self.events = []

    def change(self, phase):
        self.events.append(dict(time_s=self.time, previous=self.phase, phase=phase))
        self.phase = phase; self.elapsed = 0.; self.held = 0.

    def command(self, q, position, rotation, coordinate, speed, finger_forces, dt):
        self.time += dt; self.elapsed += dt
        grasp = np.asarray(position) + rotation @ self.local_grasp
        fingers_contact = np.all(np.asarray(finger_forces) > .08)
        self.contact_seen |= bool(np.any(np.asarray(finger_forces) > .08))
        self.grasp_contacts |= bool(fingers_contact)
        if self.grasp_point is None:
            self.grasp_point = grasp.copy()
            self.command_position = grasp + self.approach_offset
        opening = .003 if self.drawer else .032
        goal = self.command_position.copy()
        measured_tool = self.ik.fk(q[self.ids[:6]], self.offset)
        def reached(p):
            return (np.linalg.norm(measured_tool[:3,3]-p) < .003 and
                    Rotation.from_matrix(self.rotation @ measured_tool[:3,:3].T).magnitude() < .025)

        if self.phase == 'approach':
            goal = grasp + self.approach_offset
            if reached(goal) and self.elapsed > .5: self.change('descend')
        elif self.phase == 'descend':
            goal = grasp
            if reached(goal) or (self.drawer and np.max(finger_forces) > .3):
                contact_pose = self.ik.fk(q[self.ids[:6]], self.offset)
                self.grasp_point = contact_pose[:3,3].copy()
                self.rotation = contact_pose[:3,:3].copy()
                self.target[self.ids[:6]] = q[self.ids[:6]]
                self.last_solve = -1.
                goal = self.grasp_point.copy(); self.command_position = goal.copy()
                self.change('grasp')
        elif self.phase == 'grasp':
            goal = self.grasp_point.copy(); opening = 0.
            if self.drawer and self.elapsed > .5:
                # Closing after first contact can lose a shallow edge. Creep
                # toward the measured handle only while the fingers are free.
                goal = grasp.copy() if np.max(finger_forces) < .15 else measured_tool[:3,3].copy()
            self.held = self.held + dt if fingers_contact else 0.
            if self.held > .25:
                self.grasp_point = measured_tool[:3,3].copy()
                if not self.drawer:
                    obj = np.eye(4); obj[:3,:3] = rotation; obj[:3,3] = position
                    self.object_to_tool = np.linalg.inv(obj) @ self.ik.fk(q[self.ids[:6]], self.offset)
                    self.lift_goal = position.copy(); self.lift_goal[2] = self.frame[2,3]
                self.change('pull' if self.drawer else 'lift')
        elif self.phase == 'pull':
            opening = 0.
            goal = self.grasp_point + self.frame[:3,1] * (-.075)
            if coordinate < -.070 and abs(speed) < .012:
                self.opened = True; self.change('push')
        elif self.phase == 'push':
            opening = 0.; goal = self.grasp_point + self.frame[:3,1] * .002
            if abs(coordinate) < .002 and abs(speed) < .012: self.change('release')
        elif self.phase == 'lift':
            opening = 0.; goal = self.grasp_point.copy()
            goal[2] = (self.frame @ np.array([0.,0.,-.05,1]))[2]
            if abs(position[2]-self.frame[2,3]) < .002: self.change('align')
        elif self.phase in ('align', 'insert'):
            opening = 0.
            local = np.array([0.,0.,-.045 if self.phase == 'align' else .014]) + self.local_grasp
            goal = (self.frame @ np.r_[local, 1])[:3]
            if self.phase == 'align' and np.linalg.norm(position-(self.frame @ np.array([0.,0.,-.045,1.]))[:3]) < .002:
                self.change('insert')
            if self.phase == 'insert' and abs(coordinate-.014) < .002 and abs(speed) < .012:
                self.held += dt
                if self.held > .3: self.change('release')
        elif self.phase == 'release':
            goal = self.command_position.copy()
            if self.elapsed > .7: self.change('retreat')
        elif self.phase == 'retreat':
            goal = self.grasp_point + self.approach_offset
            if not self.drawer:
                goal = self.command_position.copy(); goal[2] = self.grasp_point[2]+.12
            if reached(goal) and self.elapsed > 1.: self.change('settle')
        elif self.phase == 'settle':
            goal = self.command_position.copy()
            if self.elapsed > self.cfg['expert']['success_hold_s']: self.done = True
        if not self.drawer and self.phase in ('lift', 'align', 'insert') and self.object_to_tool is not None:
            desired = self.frame.copy()
            if self.phase == 'lift':
                desired[:3,3] = self.lift_goal
            else:
                desired[:3,3] = (self.frame @ np.array([0.,0.,-.045 if self.phase == 'align' else .014,1.]))[:3]
            tool = desired @ self.object_to_tool
            if self.phase == 'insert':
                self.correction += (desired[:3,3]-position)*dt*.5
                self.correction = np.clip(self.correction, -.004, .004)
                error = Rotation.from_matrix(desired[:3,:3] @ rotation.T).as_rotvec()
                self.rotation_correction = np.clip(self.rotation_correction+error*dt*.5,-.04,.04)
            goal = tool[:3,3] + self.correction
            self.rotation = Rotation.from_rotvec(self.rotation_correction).as_matrix() @ tool[:3,:3]
        if self.elapsed > self.cfg['expert']['phase_timeout_s']:
            self.failed_reason = 'Timed out in '+self.phase; self.done = True
        # Cartesian and joint velocity limits prevent discontinuous setpoints.
        delta = goal-self.command_position; distance = np.linalg.norm(delta)
        speed_limit = self.cfg['expert']['cartesian_speed_m_s']
        if self.drawer and self.phase in ('descend', 'grasp') and distance < .025:
            speed_limit = min(speed_limit, .006)
        limit = speed_limit * dt
        self.command_position += delta * min(1., limit/max(distance, 1e-12))
        if self.time-self.last_solve >= 1/self.cfg['control_hz']:
            arm = self.ik.solve(self.command_position, self.rotation, self.offset)
            self.last_arm = arm; self.last_solve = self.time
        arm_delta = self.last_arm-self.target[self.ids[:6]]
        self.target[self.ids[:6]] += np.clip(arm_delta, -.8*dt, .8*dt)
        # Bound servo lead to avoid accumulating a hidden target through contact.
        self.target[self.ids[:6]] = np.clip(self.target[self.ids[:6]],q[self.ids[:6]]-.12,q[self.ids[:6]]+.12)
        current = self.target[self.ids[6]]
        current += np.clip(opening-current,-.025*dt,.025*dt)
        self.target[self.ids[6:]] = [current,-current]
        return self.target.copy()


def run_episode(*args, **kwargs):
    from .manipulation_runtime import run_episode as run
    return run(*args, **kwargs)
