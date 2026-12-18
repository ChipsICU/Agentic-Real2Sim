"""Legacy reduced reference-tracking experiment; no free object collision.

The physical replay/expert runtime is common.expert.runtime. This model is
retained for inspecting the older 1D force-observation reconstruction only.
"""
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from robots.split_aloha.paths import PIPER_XML as XML
from .contact import contact_force


def rollout(recording, report, stiffness_scale=1., payload=None):
    model=mj.MjModel.from_xml_path(str(XML))
    model.opt.timestep=1/240
    model.body_gravcomp[:]=0
    model.geom_contype[:]=0;model.geom_conaffinity[:]=0
    model.actuator_gainprm[:]=0;model.actuator_biasprm[:]=0
    model.eq_active0[:]=0;model.dof_frictionloss[:]=0
    data=mj.MjData(model);inverse=mj.MjData(model)
    q=recording["qpos"]
    reference=np.column_stack([q[:,:6],q[:,6]/2,-q[:,6]/2])
    smooth=savgol_filter(reference,7,3,axis=0)
    spline=CubicSpline(recording["time_s"],smooth,axis=0)
    data.qpos[:]=spline(0); data.qvel[:]=spline(0,1)
    contact=report["contact"]; tool=model.body("link6").id
    k=contact["stiffness_n_m"]*stiffness_scale
    c=contact["damping_ns_m"]*stiffness_scale
    z0=contact["contact_plane_tool_tip_base_z_m"]
    n=round(recording["time_s"][-1]*240)+1
    rows=[]; poses=[]
    for tick in range(n):
        t=tick/240;frame=t*report["fps"]
        target=spline(t);velocity=spline(t,1);acceleration=spline(t,2)
        mj.mj_forward(model,data)
        p=data.xpos[tool]+data.xmat[tool].reshape(3,3)@[0,0,.13503]
        jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
        mj.mj_jac(model,data,jp,jr,p,tool)
        vz=jp[2]@data.qvel
        enabled=contact["press_window_frames"][0]<=frame<=contact["press_window_frames"][1]
        force=float(contact_force(z0,p[2],vz,k,c)) if enabled else 0.
        # Computed-torque tracking: all commands are forces, never state writes.
        inverse.qpos[:]=data.qpos;inverse.qvel[:]=data.qvel
        inverse.qacc[:]=acceleration+2500*(target-data.qpos)+100*(velocity-data.qvel)
        mj.mj_inverse(model,inverse)
        nominal_force=np.interp(t,recording["time_s"],recording["force_calibrated_n"])
        motor=inverse.qfrc_inverse.copy()-jp[2]*nominal_force
        payload_tau=np.zeros(model.nv)
        if payload is not None:
            # Reduced prescribed 60 g load model, including signed acceleration
            # reaction. COM Jacobian also supplies the moment about the wrist.
            fw=np.array([np.interp(t,payload['time_s'],payload['payload_force_world_n'][:,j]) for j in range(3)])
            Rbase=np.asarray(report['layout']['left_base'])[:3,:3]
            point=data.xpos[tool]+data.xmat[tool].reshape(3,3)@payload['com_offset_in_wrist_m']
            Jcom=np.zeros((3,model.nv));Jrot=np.zeros_like(Jcom)
            mj.mj_jac(model,data,Jcom,Jrot,point,tool)
            payload_tau=Jcom.T@(Rbase.T@fw)
            motor-=payload_tau
        data.qfrc_applied[:]=motor+jp[2]*force+payload_tau
        rows.append(np.r_[t,data.qpos[:6],force,motor[:6]])
        if tick%8==0:
            poses.append(data.qpos.copy())
        if tick<n-1:mj.mj_step(model,data)
    return np.asarray(rows),np.asarray(poses)


