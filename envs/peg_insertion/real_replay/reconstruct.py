"""Reconstruct an ALOHA recording without altering the source or task defaults.

The measured motion replay and the fitted force model are deliberately distinct.
An externally supplied force peak sets the otherwise unobservable effort scale.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from ..paths import PACKAGE, ROBOT_XML as XML
from envs.common.physics.contact import MODEL_NAME, contact_force


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                              default=lambda x: np.asarray(x).tolist()) + "\n")


def load_episode(path, fps):
    with h5py.File(path, "r") as f:
        out = {k: np.asarray(f["observations/" + k], dtype=float)
               for k in ("qpos", "qvel", "effort")}
        out["action"] = np.asarray(f["action"], dtype=float)
        out["image_shape"] = f["observations/images/cam_high"].shape
    n = len(out["qpos"])
    if any(out[k].shape != (n, 14) for k in ("qpos", "qvel", "effort", "action")):
        raise ValueError("Expected synchronized 14-column ALOHA arrays")
    if not all(np.isfinite(out[k]).all() for k in ("qpos", "qvel", "effort", "action")):
        raise ValueError("Non-finite source data")
    out["time"] = np.arange(n) / fps
    return out


from envs.common.physics.recording import kinematics, free_effort_fit, fit_contact


def estimate_layout(kin, force, fps):
    """Use measured pickup/press FK and known local asset dimensions."""
    tip = kin["tip"]
    peak = int(force.argmax())
    # Fixed known table height; adjust common robot height to the fully loaded
    # plug top. Absolute world height is a coordinate convention, not observed.
    base_z = .77 + .032 + .040 - tip[peak, 2]
    R = Rotation.from_euler("z",90,degrees=True).as_matrix()
    left = np.eye(4); left[:3,:3] = R
    left[:3,3] = [-.306, -.4265, base_z]
    right = left.copy(); right[0,3] = .306
    world_tip = tip @ R.T + left[:3,3]
    pickup = np.median(world_tip[365:402],axis=0)
    goal = world_tip[peak].copy(); goal[2] -= .040
    holder = pickup.copy(); holder[1] += .04; holder[2] = .77
    socket = goal.copy(); socket[:2] += [.065,.007]; socket[2] = .802
    return dict(left_base=left, right_base=right, table_top_z_m=.77,
                holder_translation_m=holder, socket_translation_m=socket,
                goal_translation_m=goal, pickup_top_m=pickup,
                assumptions=["Table height 0.77 m fixes world-height gauge",
                             "Bundled 40 mm plug, 32 mm strip and 20 mm holder dimensions",
                             "Target is the leftmost outlet (Outlet1)",
                             "Initial geometry from pickup/peak FK, refined against object image landmarks",
                             "Final base height and object XY use joint image/kinematic fitting"],
                world_tip=world_tip)


def fit_camera(kin, layout):
    """Image annotations are explicit, reproducible measurements, not ground truth."""
    # Distal closed-finger centers in the source cam_high (640x480).
    annotations = np.array([[250,88,238],[800,282,198],[825,279,224],
                            [850,280,228],[875,282,229],[900,282,236],
                            [925,282,237],[950,280,237],[975,279,240],
                            [1000,278,244],[1025,277,249],[1050,280,244]],float)
    points = layout["world_tip"][annotations[:,0].astype(int)]
    pixels = annotations[:,1:]
    # Initial view from robot toward table. Object corners improve the short
    # tool-only baseline, which cannot determine focal length reliably.
    center = np.asarray(layout["socket_translation_m"])
    corners = np.array([[-.104,.027,0],[.104,.027,0],[.104,-.027,0],[-.104,-.027,0]])+center
    corner_pixels = np.array([[242,262],[442,268],[451,291],[235,284]],float)
    allpoints=np.vstack([points,corners]); allpixels=np.vstack([pixels,corner_pixels])
    K=np.array([[487.44,0,321.79],[0,487.44,217.12],[0,0,1.]])
    ok, rv, tv=cv2.solvePnP(allpoints,allpixels,K,None,flags=cv2.SOLVEPNP_SQPNP)
    if not ok: raise RuntimeError("Camera pose fitting failed")
    holder_pixels=np.array([[88,255],[186,256],[136,342],[37,342]],float)
    plug_pixels=np.array([[98,273],[278,238]],float)
    measured=np.vstack([pixels,corner_pixels,holder_pixels,plug_pixels])
    def geometry(x):
        holder=np.asarray(layout["holder_translation_m"])+np.r_[x[6:8],0]
        socket=center+np.r_[x[8:10],0]
        tool=points+[0,0,x[10]]
        strip=corners+np.r_[x[8:10],0]
        plate=holder+np.array([[-.04,.08,.02],[.04,.08,.02],
                              [.04,-.08,.02],[-.04,-.08,.02]])
        plugs=np.array([holder+[0,-.04,.06],socket+[-.065,-.007,.04]])
        return np.vstack([tool,strip,plate,plugs])
    def residual(x):
        pred=cv2.projectPoints(geometry(x),x[:3],x[3:6],K,None)[0].reshape(-1,2)
        weights=np.r_[np.ones(len(points)),np.full(8,2.),np.full(2,3.)]
        return np.r_[((pred-measured)*weights[:,None]).ravel(),x[6:10]/.03,x[10]/.03]
    fit=least_squares(residual,np.r_[rv.ravel(),tv.ravel(),np.zeros(5)],
                      bounds=(np.r_[np.full(6,-np.inf),np.full(5,-.07)],
                              np.r_[np.full(6,np.inf),np.full(5,.07)]),
                      loss="soft_l1",f_scale=3)
    R=cv2.Rodrigues(fit.x[:3])[0]
    camera=np.eye(4); camera[:3,:3]=R.T;camera[:3,3]=-R.T@fit.x[3:6]
    pred=cv2.projectPoints(geometry(fit.x),fit.x[:3],fit.x[3:6],K,None)[0].reshape(-1,2)
    layout["holder_translation_m"]=np.asarray(layout["holder_translation_m"])+np.r_[fit.x[6:8],0]
    layout["socket_translation_m"]=center+np.r_[fit.x[8:10],0]
    layout["goal_translation_m"]=layout["socket_translation_m"]+[-.065,-.007,0]
    for side in ["left_base","right_base"]:layout[side][2,3]+=fit.x[10]
    layout["world_tip"][:,2]+=fit.x[10]
    layout["pickup_top_m"]=layout["holder_translation_m"]+[0,-.04,.06]
    layout["image_fitted_base_z_correction_m"]=float(fit.x[10])
    # Estimate shallow height from the observed top-center displacement (4 px).
    goal=layout["goal_translation_m"]
    def top_error(dz):
        pt=(goal+[0,0,.04+dz[0]])[None]
        return cv2.projectPoints(pt,fit.x[:3],fit.x[3:6],K,None)[0].reshape(2)-[277,234]
    shallow=least_squares(top_error,[.004],bounds=(0,.02)).x[0]
    layout["shallow_depth_above_seated_m"]=float(shallow)
    return dict(intrinsics=K, world_from_opencv_camera=camera,
                annotations=annotations, strip_corner_pixels=corner_pixels,
                holder_corner_pixels=holder_pixels,plug_top_pixels=plug_pixels,
                reprojection_rmse_px=float(np.sqrt(np.mean((pred-measured)**2))),
                projected=pred, measured=measured,
                note="Manual approximate pixels; factory intrinsics assumed, distortion unknown")


def plot_report(out, src, kin, force, predicted, baseline, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t=src["time"]
    fig, axes=plt.subplots(4,2,figsize=(13,11),sharex=True)
    for j,ax in enumerate(axes.ravel()[:6]):
        ax.plot(t,src["effort"][:,j],label="Recorded SDK estimate",lw=1)
        ax.plot(t,predicted[:,j],label="Identified observation model",lw=1)
        ax.set_ylabel(f"Joint {j+1} SDK torque [Nm]");ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    axes[3,0].plot(t,force); axes[3,0].axhline(report["target_peak_force_n"],ls="--",color="r")
    axes[3,0].set_ylabel("Calibrated force [N]")
    axes[3,1].plot(t,kin["tip"][:,2]);axes[3,1].set_ylabel("Tool tip base Z [m]")
    for ax in axes[-1]:ax.set_xlabel("Time [s]")
    fig.suptitle("Measured-motion reconstruction / force peak imposed for calibration")
    fig.tight_layout();fig.savefig(out/"fit.png",dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,default=PACKAGE/"data/runs/peg_insertion")
    p.add_argument("--fps",type=float,default=30)
    p.add_argument("--peak-force",type=float,default=41.7)
    p.add_argument("--press-start",type=int,default=835)
    p.add_argument("--press-end",type=int,default=1058)
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.fps<=0 or args.peak_force<=0: p.error("Positive fps and peak required")
    src=load_episode(args.source,args.fps)
    if not 0<=args.press_start<args.press_end<len(src["time"]):p.error("Invalid press window")
    kin=kinematics(src["qpos"],args.fps)
    kin["joint_q"]=src["qpos"][:,:6]
    idx=np.arange(len(src["time"]))
    free=(idx<280)|((idx>430)&(idx<565))|((idx>780)&(idx<825))|(idx>1090)
    baseline,coeff,holdout=free_effort_fit(kin,src["effort"],free)
    force,predicted,contact=fit_contact(kin["tip"],kin["jac"],src["effort"],baseline,
                                       args.fps,[args.press_start,args.press_end],args.peak_force)
    layout=estimate_layout(kin,force,args.fps)
    camera=fit_camera(kin,layout)
    report=dict(source=str(args.source.resolve()),frame_count=len(idx),fps=args.fps,
                duration_s=len(idx)/args.fps, target_peak_force_n=args.peak_force,
                mode="measured kinematic replay plus calibrated inverse dynamics",
                contact=contact,free_model_coefficients=coeff,
                coefficient_columns=["nominal inverse dynamics scale","viscous","Coulomb","offset","Dahl memory"],
                source_metadata=dict(fps_confirmed_by_user=bool(args.fps==30),
                     joint_effort_unit="N m (SDK estimate from motor current times fixed coefficient)",
                     effort_includes="gravity, friction, inertial and contact contributions",
                     independent_joint_torque_sensor=False,
                     gripper_effort_unit="N m by SDK definition; not jaw force in N",
                     columns="0:6 left joints; 6 left gripper; 7:13 right joints; 13 right gripper"),
                effort_rmse_all=np.sqrt(np.mean((predicted-src["effort"][:,:6])**2,axis=0)),
                effort_rmse_heldout_free=np.sqrt(np.mean((baseline[holdout]-src["effort"][holdout,:6])**2,axis=0)),
                effort_rmse_press=np.sqrt(np.mean((predicted[args.press_start:args.press_end+1]-src["effort"][args.press_start:args.press_end+1,:6])**2,axis=0)),
                layout={k:v for k,v in layout.items() if k!="world_tip"},camera=camera,
                limitations=["No timestamps stored; user confirmed 30 Hz sampling",
                             "No measured wrench: 41.7 N is imposed, force history is model-dependent",
                             "SDK torque is a current-based estimate, not an independent output torque measurement; fitted observation gains are effective calibration",
                             "Only normal contact modeled; lateral load, cable load and wrist moments omitted",
                             "Motion replay is exact at sampled qpos; not a free-running physics reproduction",
                             "Plug is attached during measured grasp, then follows an estimated seating path",
                             "Single-view geometry and contact phase annotations are estimates, not measured poses"],
                events_frames=dict(grasp=398,lift=410,release=655,close_for_press=782,
                                   press_start=args.press_start,peak=contact["peak_frame"],withdraw=1060))
    digest=hashlib.sha256()
    with args.source.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):digest.update(chunk)
    report["source_sha256"]=digest.hexdigest()
    np.savez_compressed(out/"reconstruction.npz",time_s=src["time"],qpos=src["qpos"],
                        qvel_recorded=src["qvel"],action=src["action"],effort_recorded=src["effort"],
                        effort_fitted=predicted,effort_free_baseline=baseline,
                        force_calibrated_n=force,tip_base_m=kin["tip"],
                        jacobian=kin["jac"],left_body_poses=kin["poses"],
                        body_names=kin["body_names"])
    write_json(out/"report.json",report)
    plot_report(out,src,kin,force,predicted,baseline,report)
    print(json.dumps({"output":str(out),"contact":contact,
                      "effort_rmse_press":report["effort_rmse_press"],
                      "camera_rmse_px":camera["reprojection_rmse_px"]},default=lambda x:np.asarray(x).tolist(),indent=2))


if __name__=="__main__":main()
