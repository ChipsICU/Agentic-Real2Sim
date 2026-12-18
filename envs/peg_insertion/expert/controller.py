"""Arm-only actuator interface; cannot move objects, the chassis or the lift."""

import numpy as np
from isaacsim.core.experimental.utils.backend import use_backend


class ArmOnlyController:
    def __init__(self, robot, ik, names, side="LeftArm", parameters=None):
        if side not in ("LeftArm", "RightArm"):
            raise ValueError(side)
        self.robot, self.ik = robot, ik
        self.arm = [names.index(f"{side}_joint{i}") for i in range(1, 7)]
        self.fingers = [names.index(f"{side}_joint7"), names.index(f"{side}_joint8")]
        self.allowed = self.arm + self.fingers
        self.parameters = parameters or dict(joint_kp=1200.,joint_kd=60.,max_joint_effort_nm=100.)

    def apply(self, command, q, dq):
        other = np.ones(len(command), dtype=bool)
        other[self.allowed] = False
        if np.any(command[other] != 0):
            raise ValueError("Expert attempted to command an inactive actuator")
        if np.any(command[self.arm] < self.ik.bounds[0]) or np.any(
            command[self.arm] > self.ik.bounds[1]
        ):
            raise ValueError("Expert joint target exceeded the source limits")
        if (
            not 0 <= command[self.fingers[0]] <= 0.035
            or abs(command[self.fingers].sum()) > 1e-9
        ):
            raise ValueError("Invalid coupled gripper target")
        gravity = self.ik.gravity(np.r_[q[self.arm], q[self.fingers]])[:6]
        error = command[self.arm] - q[self.arm]
        p=self.parameters;limit=p['max_joint_effort_nm']
        total = np.clip(gravity + p['joint_kp'] * error - p['joint_kd'] * dq[self.arm], -limit, limit)
        source_drive = np.clip(160 * error - 16 * dq[self.arm], -100, 100)
        effort = np.zeros_like(command)
        effort[self.arm] = total - source_drive
        with use_backend("tensor", raise_on_fallback=True):
            self.robot.set_dof_position_targets(command[None])
            self.robot.set_dof_efforts(effort[None])
        return effort, total
