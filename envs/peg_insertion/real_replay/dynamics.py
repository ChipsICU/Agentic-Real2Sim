"""Forward integrate a reference-tracking arm against the calibrated contact law.

This is a controller-driven reduced contact simulation, not measured-action
validation or an independent force validation. No positions are reset in rollout.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from envs.common.physics.contact import contact_force
from .reconstruct import XML, write_json


from envs.common.physics.reduced import rollout


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("episode",type=Path)
    args=p.parse_args();out=args.episode
    z=np.load(out/"reconstruction.npz");report=json.loads((out/"report.json").read_text())
    payload=np.load(out/'end_effector_wrench.npz') if (out/'end_effector_wrench.npz').exists() else None
    rows,q=rollout(z,report,payload=payload)
    # Refine against the externally supplied peak, never claim this is validation.
    scale=1.
    for _ in range(3):
        if abs(rows[:,7].max()-report["target_peak_force_n"])<.001:break
        scale*=report["target_peak_force_n"]/rows[:,7].max()
        rows,q=rollout(z,report,scale,payload=payload)
    ref=z["qpos"][:len(q),:6];error=q[:,:6]-ref
    metrics=dict(engine="MuJoCo",physics_hz=240,controller="computed torque, Kp=2500, Kd=100",
                 contact="reduced unilateral normal spring/damper, J^T reaction",
                 contact_stiffness_scale=scale,peak_force_n=float(rows[:,7].max()),
                 target_peak_force_n=report["target_peak_force_n"],
                 joint_rmse_rad=np.sqrt(np.mean(error**2,axis=0)),
                 joint_max_abs_error_rad=np.max(np.abs(error),axis=0),
                 peak_actual_motor_torque_nm=np.max(np.abs(rows[:,8:14]),axis=0),
                 position_resets_after_initialization=0,
                 prescribed_payload_mass_kg=.060 if payload is not None else None,
                 limitations=["Uses an identified 1D environment, not collision-resolved insertion",
                              "Reference-tracking controller uses recorded qpos, not recorded action",
                              "SDK current-based torque estimates differ from nominal-model motor torques; effective observation calibration is required",
                              "Peak is used for calibration, not independent validation",
                              "Payload uses prescribed COM gravity/inertia reaction through COM Jacobian; not a coupled free plug body",
                              "Grasp collision, lateral contact and plug rotational inertia excluded from this reduced rollout"])
    write_json(out/"dynamics_report.json",metrics)
    np.savez_compressed(out/"dynamics.npz",time_s=rows[:,0],qpos=rows[:,1:7],
                        force_n=rows[:,7],motor_torque_nm=rows[:,8:14],
                        sampled_qpos=q)
    print(json.dumps(metrics,indent=2,default=lambda x:np.asarray(x).tolist()))


if __name__=="__main__":main()
