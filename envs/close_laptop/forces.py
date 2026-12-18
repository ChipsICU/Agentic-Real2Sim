"""Explicitly model-derived lid load, kept separate from recorded joint effort."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import savgol_filter
from envs.common.physics.hinge import required_hinge_effort


from envs.common.physics.laptop import load_profile, gravity_torque, passive_torque


def export(output,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output);rec=np.load(output/'recording.npz');states=np.load(output/'visual_states.npz')
    reconstructed=np.load(output/'contact_reconstruction.npz')
    p=load_profile(cfg);t=states['time_s'];q=np.deg2rad(states['lid_angle_deg']);dt=1/cfg['control_hz']
    velocity=savgol_filter(q,15,3,deriv=1,delta=dt)
    acceleration=savgol_filter(q,15,3,deriv=2,delta=dt)
    first,last=cfg['contact_reconstruction']['contact_frames']
    contact_active=(np.arange(len(t))>=first)&(np.arange(len(t))<=last)&(reconstructed['contact_gap_m']<=.001)
    closing=(velocity<-.015)&contact_active
    # Net load already includes mechanism and gravity. Do not add gravity twice.
    tau=np.where(closing, required_hinge_effort(acceleration,p['hinge_inertia_kg_m2'],
                 p['effective_even_load_nm']['nominal'],p['effective_odd_resistance_nm']['nominal'],-1.),0.)
    force=-tau/p['force_lever_arm_m']
    normal=np.column_stack([np.zeros(len(q)),-np.sin(q),-np.cos(q)])
    yaw=Rotation.from_euler('z',cfg['layout']['laptop_yaw_deg'],degrees=True).as_matrix()
    normal=normal@yaw.T
    contact=np.array([0,-p['force_lever_arm_m'],.0047])
    local=np.array([Rotation.from_euler('x',-a).apply(contact)+[0,.1125,.0103] for a in q])
    world=local@yaw.T+cfg['layout']['laptop_translation_m']
    contact_local=reconstructed['contact_point_lid_m']
    lever=-contact_local[:,1]
    contact_force=np.divide(-tau,lever,out=np.zeros(len(q)),where=closing&(lever>1e-4))
    contact_world=np.array([Rotation.from_euler('x',-a).apply(point)+[0,.1125,.0103]
                            for a,point in zip(q,contact_local)])@yaw.T+cfg['layout']['laptop_translation_m']
    path=output/'forces';path.mkdir(exist_ok=True)
    np.savez_compressed(path/'model_force.npz',time_s=t,lid_angle_rad=q,lid_velocity_rad_s=velocity,
        lid_acceleration_rad_s2=acceleration,closing=closing,external_hinge_torque_nm=tau,
        equivalent_edge_force_n=force,equivalent_edge_force_world_n=force[:,None]*normal,
        edge_normal_world=normal,equivalent_application_point_world_m=world,
        contact_active=contact_active,contact_gap_m=reconstructed['contact_gap_m'],
        contact_point_world_m=contact_world,contact_lever_arm_m=lever,
        model_contact_normal_force_n=contact_force,
        quasi_static_force_bounds_n=np.array([2.,3.]),quasi_static_force_nominal_n=2.5)
    a=0 if cfg['episode']=='left' else 7
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True)
    ax[0].plot(t,np.rad2deg(q));ax[0].set_ylabel('Lid angle (deg)')
    ax[1].plot(t,force,label='Model: edge-normal force')
    ax[1].plot(t,contact_force,label='Model: reconstructed contact lever',alpha=.8)
    ax[1].fill_between(t,np.where(closing,2.,0),np.where(closing,3.,0),alpha=.2,label='Source quasi-static 2–3 N prior')
    ax[1].set_ylabel('Force on lid (N)');ax[1].legend(loc='upper right')
    for j in range(6):ax[2].plot(t,rec['effort'][:,a+j],label=f'J{j+1}',lw=1)
    ax[2].set_ylabel('Recorded SDK effort');ax[2].set_xlabel('Original recording time (s)');ax[2].legend(ncol=6,fontsize=8)
    for x in ax:x.grid(alpha=.25)
    fig.suptitle(cfg['episode'].title()+' closing: contact-constrained angle / model force / recorded effort')
    fig.tight_layout();fig.savefig(path/'force_and_effort.png',dpi=160);plt.close(fig)
    np.savetxt(path/'model_force.csv',np.c_[t,np.rad2deg(q),velocity,force,tau,force[:,None]*normal,contact_active,lever,contact_force],delimiter=',',
        header='time_s,lid_angle_deg,lid_velocity_rad_s,model_edge_force_n,model_hinge_torque_nm,world_fx_n,world_fy_n,world_fz_n,contact_active,contact_lever_m,model_contact_normal_force_n',comments='')
    report={'force_kind':'Model-derived, not measured contact force or joint-effort inversion',
        'model':'tau=I*qddot+G-mu during closing; no added native gravity',
        'source_quasi_static_closing_force_n':[2.,3.],'source_nominal_closing_force_n':2.5,
        'source_opening_force_n':6.,'lever_arm_m':p['force_lever_arm_m'],
        'peak_model_edge_force_n':float(force.max()),'median_moving_force_n':float(np.median(force[closing])),
        'timebase':'Original 500 samples at 30 Hz; frame-aligned to replay',
        'zero_semantics':'Zero outside detected closing motion means force is not inferred there; no post-closure holding load inferred.',
        'recorded_effort':'Unmodified in recording.npz; SDK motor-current estimate, not an end-effector load cell.',
        'contact_reconstruction':'Loads are gated by reconstructed geometric contact. Contact-normal force uses the closest point on the finite lid and assumes a lid-normal applied force; it is not a solved contact wrench.',
        'limitations':['Angle second derivative is sensitive to reconstruction and smoothing.',
                       '2–3 N is a source prior; a match to that interval is not independent validation.',
                       'Equivalent edge force uses 0.225 m; the separate model_contact_normal_force_n uses the reconstructed contact lever. Neither is a measured or simulated contact force.']}
    (path/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('FORCES_OK',cfg['episode'],report['peak_model_edge_force_n'],flush=True)
