"""Bounded IK from the unchanged bundled Piper MJCF; no simulation state writes."""

import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class ArmIK:
    def __init__(self, xml, world_from_base, tcp_z=0.09):
        self.model = mj.MjModel.from_xml_path(str(xml))
        self.data = mj.MjData(self.model)
        self.base = np.asarray(world_from_base)
        self.tool = self.model.body("link6").id
        self.offset = np.array([0.0, 0.0, tcp_z])
        self.bounds = self.model.jnt_range[:6].T.copy()
        self.last = np.array([0.0, 1.8, -1.8, 0.0, 0.5, 0.0])

    def fk(self, q, offset=None):
        self.data.qpos[:6] = q
        mj.mj_forward(self.model, self.data)
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[self.tool].reshape(3, 3)
        T[:3, 3] = self.data.xpos[self.tool] + T[:3, :3] @ (
            self.offset if offset is None else offset
        )
        return self.base @ T

    def solve(self, position, rotation, offset=None):
        desired = Rotation.from_matrix(rotation)

        def residual(q):
            T = self.fk(q, offset)
            return np.r_[
                T[:3, 3] - position,
                0.15 * (desired * Rotation.from_matrix(T[:3, :3]).inv()).as_rotvec(),
            ]

        best = None
        for seed in [
            self.last,
            [0, 2, -1.5, 0, 0.8, 0],
            [0, 1.4, -2.1, 0, -0.5, 0],
            [0.7, 2.5, -0.7, 1, 0.5, 1],
        ]:
            sol = least_squares(
                residual,
                np.clip(seed, *self.bounds),
                bounds=self.bounds,
                max_nfev=140,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            if best is None or np.linalg.norm(sol.fun) < np.linalg.norm(best.fun):
                best = sol
            if np.linalg.norm(best.fun) < 1e-5:
                break
        if np.linalg.norm(best.fun) > 1e-4:
            raise RuntimeError(
                f"Unreachable arm target {position}: residual {best.fun}"
            )
        self.last = best.x.copy()
        return self.last.copy()

    def gravity(self, q):
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        mj.mj_forward(self.model, self.data)
        return self.data.qfrc_bias.copy()

    def solve_position(self, position, preferred_rotation, offset=None):
        """Reach a surface point with soft orientation, retaining bounded joints.

        A pushing contact constrains position but leaves tool roll/orientation
        free. A strict six-axis pose would unnecessarily reject such contacts.
        """
        desired = Rotation.from_matrix(preferred_rotation)
        def residual(q):
            T = self.fk(q, offset)
            return np.r_[30*(T[:3,3]-position),
                         .02*(desired*Rotation.from_matrix(T[:3,:3]).inv()).as_rotvec()]
        best = least_squares(residual, np.clip(self.last,*self.bounds),
            bounds=self.bounds, max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        error = np.linalg.norm(self.fk(best.x,offset)[:3,3]-position)
        if error>.001:
            raise RuntimeError(f'Unreachable contact point {position}: position error {error:.6f} m')
        self.last=best.x.copy()
        return self.last.copy()

    def solve_surface(self, position, preferred_rotation, vertices):
        """Place the entire closed finger hull outside a finite surface plane.

        Tangential position uses the hull centre; normal position uses its
        nearest vertex. This remains valid when soft orientation changes.
        """
        normal=-preferred_rotation[:,2]
        centre=(vertices.min(0)+vertices.max(0))/2
        desired=Rotation.from_matrix(preferred_rotation)
        def error(q):
            T=self.fk(q,np.zeros(3));R=T[:3,:3];p=T[:3,3]
            delta=p+R@centre-position
            tangent=delta-normal*(delta@normal)
            gap=np.min((vertices@R.T+p-position)@normal)
            return tangent+normal*gap,T
        def residual(q):
            delta,T=error(q)
            rotation=(desired*Rotation.from_matrix(T[:3,:3]).inv()).as_rotvec()
            return np.r_[30*delta,.02*rotation]
        best=least_squares(residual,np.clip(self.last,*self.bounds),bounds=self.bounds,
                           max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        if np.linalg.norm(error(best.x)[0])>.001:
            for seed in ([0,2,-1.5,0,.8,0], [0,1.4,-2.1,0,-.5,0],
                         [.7,2.5,-.7,1,.5,1], [-.7,2.5,-.7,-1,.5,-1]):
                candidate=least_squares(residual,np.clip(seed,*self.bounds),bounds=self.bounds,
                    max_nfev=180,ftol=1e-9,xtol=1e-9,gtol=1e-9)
                if np.linalg.norm(candidate.fun)<np.linalg.norm(best.fun): best=candidate
                if np.linalg.norm(error(best.x)[0])<.001: break
        distance=np.linalg.norm(error(best.x)[0])
        if distance>.001:
            raise RuntimeError(f'Unreachable finger surface: error {distance:.6f} m')
        self.last=best.x.copy()
        return self.last.copy()
