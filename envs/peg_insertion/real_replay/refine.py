"""Episode-specific contact-constrained pose and source-derived table appearance."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from .reconstruct import XML, write_json
from ..paths import recorded_path
from envs.common.physics import smoothstep


def table_transform(report):
    K=np.asarray(report['camera']['intrinsics'])
    T=np.asarray(report['camera']['world_from_opencv_camera'])
    # Visible far table edge measured in cam_high, independent of robot/object fit.
    points=[]
    for u,v in [(0,213),(640,216)]:
        ray=T[:3,:3]@np.linalg.solve(K,[u,v,1])
        points.append(T[:3,3]+ray*(.77-T[2,3])/ray[2])
    # User requested the original axis-aligned orientation. Fit only the
    # center of the rear edge; camera roll must not rotate the physical table.
    ray=T[:3,:3]@np.linalg.solve(K,[320,214.5,1])
    center=T[:3,3]+ray*(.77-T[2,3])/ray[2]
    pose=np.eye(4);pose[1,3]=center[1]-.30
    return pose,dict(edge_pixels=[[0,213],[640,216]],yaw_deg=0.,
                     translation_m=pose[:3,3],method='Original axis-aligned orientation; rear-edge center translation only')


def constrain_contact(stage,episode,report,recording,paths,world,plug,settings=None):
    """Minimal wrist pose correction with actual visible finger mesh support.

    Raw qpos remains untouched. A smoothed nonnegative normal displacement is
    realized using inverse kinematics; every corrected link comes from FK.
    This is a geometric reconstruction, not collision-driven dynamics.
    """
    import mujoco as mj
    from pxr import Usd, UsdGeom
    prefix='/World/Robot/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6'
    tool_idx=paths.index(prefix)
    cache=UsdGeom.XformCache()
    samples=[]
    for name in ['link7','link8']:
        path=prefix+'/'+name;prim=stage.GetPrimAtPath(path)
        body_T=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        pts=[]
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh) and 'collision' not in str(child.GetPath()).lower():
                mesh=UsdGeom.Mesh(child);vertices=np.asarray(mesh.GetPointsAttr().Get())
                if vertices.size:
                    relative=np.linalg.inv(body_T)@np.asarray(cache.GetLocalToWorldTransform(child)).T
                    pts.append(vertices@relative[:3,:3].T+relative[:3,3])
        points=np.unique(np.round(np.concatenate(pts),7),axis=0)
        samples.append((paths.index(path),points))
    settings=settings or {}
    n=len(world);raw_low=np.full(n,np.inf)
    for idx,points in samples:
        z=np.einsum('nj,pj->np',world[:,idx,2,:3],points)+world[:,idx,2,3,None]
        raw_low=np.minimum(raw_low,z.min(axis=1))
    top=plug[:,2,3]+.04
    extra=float(settings.get('pre_press_clearance_m',0.))
    if not 0<=extra<=.02:
        raise ValueError('Pre-press clearance must be in [0, 20 mm]')
    start=int(settings.get('clearance_start_frame',report['events_frames']['release']+80))
    if extra:
        # A partially seated plug may still be above the sparse visual prior.
        # Clear it during the open-jaw withdrawal, then return to the observed
        # pressing envelope. This changes robot targets only, never plug state.
        blend=1-smoothstep(np.clip((np.arange(n)-800)/35,0,1))
        top=top+extra*blend
    xy=world[:,tool_idx,:2,3]
    active=(np.arange(n)>start)&(np.linalg.norm(xy-plug[:,:2,3],axis=1)<.09)
    lift=np.where(active,np.maximum(top+.0003-raw_low,0),0)
    # Smooth a conservative envelope; never trade smoothness for penetration.
    lift=np.maximum(lift,gaussian_filter1d(maximum_filter1d(lift, size=13),3))
    q=recording['qpos'].copy();model=mj.MjModel.from_xml_path(str(XML));state=mj.MjData(model)
    tool=model.body('link6').id;base=np.asarray(report['layout']['left_base'])
    new=world.copy();iterations=[]
    for i in np.flatnonzero(lift>1e-8):
        state.qpos[:]=np.r_[q[i,:6],q[i,6]/2,-q[i,6]/2];mj.mj_forward(model,state)
        target=state.xpos[tool].copy()+base[:3,:3].T@[0,0,lift[i]]
        rot=state.xmat[tool].reshape(3,3).copy()
        for it in range(35):
            mj.mj_forward(model,state)
            e=np.r_[target-state.xpos[tool],Rotation.from_matrix(rot@state.xmat[tool].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(e)<1e-10:break
            jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);mj.mj_jacBody(model,state,jp,jr,tool)
            J=np.vstack([jp[:,:6],jr[:,:6]])
            dq=J.T@np.linalg.solve(J@J.T+np.eye(6)*1e-10,e)
            state.qpos[:6]+=np.clip(dq,-.08,.08)
        if np.linalg.norm(e)>1e-6:raise RuntimeError(f'Contact IK failed at {i}: {e}')
        q[i,:6]=state.qpos[:6];iterations.append(it)
        for j,path in enumerate(paths):
            if '/LeftArm/' not in path:continue
            body=model.body(path.rsplit('/',1)[-1]).id
            T=np.eye(4);T[:3,:3]=state.xmat[body].reshape(3,3);T[:3,3]=state.xpos[body]
            new[i,j]=base@T
    corrected_low=np.full(n,np.inf)
    for idx,points in samples:
        z=np.einsum('nj,pj->np',new[:,idx,2,:3],points)+new[:,idx,2,3,None]
        corrected_low=np.minimum(corrected_low,z.min(axis=1))
    np.savez_compressed(episode/'contact_correction.npz',qpos_visual=q,qpos_recorded=recording['qpos'],
        lift_m=lift,finger_min_z_before=raw_low,finger_min_z_after=corrected_low,plug_top_z=top,active=active)
    result=dict(method='Nonpenetrating visible-finger support envelope + wrist pose IK; raw samples retained',
        maximum_lift_m=float(lift.max()),maximum_joint_correction_rad=float(np.abs(q-recording['qpos']).max()),
        minimum_press_clearance_m=float((corrected_low-top)[active].min()),
        maximum_original_penetration_m=float(np.maximum(top-raw_low,0)[active].max()),
        affected_frames=int(np.count_nonzero(lift>1e-8)),force_model='Original calibrated virtual compliance; not a new measured force',
        collision_scope='Full visible finger vertex support against plug top plane in post-release proximity region',
        unmodeled='Full triangle collision during grasp, plug pin/socket friction, dynamic force feedback')
    write_json(episode/'contact_report.json',result)
    return new,result


def force_artifacts(episode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads((episode/'report.json').read_text());data=np.load(episode/'reconstruction.npz')
    t=data['time_s'];f=data['force_calibrated_n'];a,b=np.asarray(report['contact']['press_window_frames'])/report['fps']
    # Payload reaction on tool: m*(g - a_COM), world frame, not its opposite
    # (the force of the tool on the payload). Rigid-body acceleration includes
    # translation + alpha x r + omega x (omega x r).
    from scipy.signal import savgol_filter
    visual=np.load(episode/'visual_states.npz');poses=visual['link_world']
    paths=visual['link_paths'].tolist();idx=next(i for i,p in enumerate(paths) if '/LeftArm/' in p and p.endswith('/link6'))
    hand=poses[:,idx];R=hand[:,:3,:3];dt=1/report['fps']
    grasp=report['events_frames']['grasp'];release=report['events_frames']['release']
    # Uniform-density plug body COM; actual COM not recorded. Pins are small.
    com=visual['plug_world'][grasp]@np.array([0,0,.02,1])
    offset=R[grasp].T@(com[:3]-hand[grasp,:3,3])
    radius=np.einsum('nij,j->ni',R,offset)
    angular_step=Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()/dt
    omega=np.vstack([angular_step[0],(angular_step[:-1]+angular_step[1:])/2,angular_step[-1]])
    omega=savgol_filter(omega,15,3,axis=0)
    alpha=savgol_filter(omega,15,3,deriv=1,delta=dt,axis=0)
    translation=savgol_filter(hand[:,:3,3],15,3,deriv=2,delta=dt,axis=0)
    from envs.common.physics.payload import carried_body_reaction
    reaction,com_acceleration,tangential,centripetal=carried_body_reaction(.060,translation,omega,alpha,radius)
    # Support/load transfer during grasp and release is not observed. Smooth
    # the ideal attached-body model over 0.2 seconds and expose the assumption.
    frame=np.arange(len(t));weight=np.clip((frame-grasp)/6,0,1)*np.clip((release-frame)/6,0,1)
    weight=smoothstep(weight)
    payload=reaction*weight[:,None]
    force_xyz=payload.copy();force_xyz[:,2]+=f
    np.savez_compressed(episode/'end_effector_wrench.npz',time_s=t,force_world_n=force_xyz,
        payload_force_world_n=payload,press_force_world_n=np.c_[np.zeros((len(t),2)),f],
        com_acceleration_m_s2=com_acceleration,tangential_acceleration_m_s2=tangential,
        centripetal_acceleration_m_s2=centripetal,payload_load_fraction=weight,plug_mass_kg=.060,
        com_offset_in_wrist_m=offset)
    carry=weight>0
    write_json(episode/'force_report.json',dict(plug_mass_kg=.060,gravity_m_s2=9.80665,
        sign_convention='Force exerted by environment/payload on end effector, world frame; +Z upward',
        formula='F_payload = m*(g - a_COM); a_COM = a_wrist + alpha cross r + omega cross (omega cross r)',
        peak_upward_n=float(force_xyz[:,2].max()),minimum_vertical_n=float(force_xyz[:,2].min()),
        peak_payload_inertial_n=float(np.linalg.norm(.060*com_acceleration[carry],axis=1).max()),
        peak_centripetal_contribution_n=float(np.linalg.norm(.060*centripetal[carry],axis=1).max()),
        assumptions=['COM at geometric center of plug body; COM and rotational inertia not measured',
            'Rigid grasp; smoothed 0.2 s load-transfer ramps near attachment/release',
            'Only payload weight/inertia and calibrated press normal modeled; cable tension, grasp impact and lateral contact unknown',
            '41.7 N remains net measured-by-user endpoint press peak, not substrate reaction plus added payload weight']))
    # Outside the identified press, no claim about total endpoint/grasp force is possible.
    identified=(t>=a)&(t<=b)
    np.savetxt(episode/'end_effector_force.csv',np.c_[t,force_xyz,payload,f,weight,identified.astype(int)],delimiter=',',
               header='time_s,Fx_world_N,Fy_world_N,Fz_world_N,payload_Fx_N,payload_Fy_N,payload_Fz_N,press_normal_model_N,payload_load_fraction,press_interval_identified',comments='')
    fig,axes=plt.subplots(2,1,figsize=(12,7),gridspec_kw={'height_ratios':[1.4,1]})
    for ax in axes:
        for j,color in enumerate(['#2c9953','#d18b22','#146fad']):
            ax.plot(t,force_xyz[:,j],color=color,lw=1.5,label=f'F{"xyz"[j]}: environment on tool')
        ax.axvspan(a,b,color='#d5eaf7',alpha=.5)
        ax.axhline(41.7,color='#b74637',ls='--',lw=1,label='User supplied peak: 41.7 N')
        ax.scatter(t[f.argmax()],f.max(),color='#b74637',zorder=5)
        ax.set_ylabel('Signed force [N]');ax.grid(alpha=.2);ax.set_ylim(-2,47)
    axes[0].set_xlim(0,50);axes[0].legend(loc='upper left')
    axes[0].text(1,20,'World +Z upward. Plug mass = 0.060 kg.\nGravity + translational/tangential/centripetal inertia included.\nUnknown cable/contact components are omitted.',fontsize=10,color='#555555')
    axes[1].set_xlim(12,24);axes[1].set_ylim(-1.1,.5);axes[1].set_xlabel('Time [s] | carried plug detail')
    fig.suptitle('Full-episode signed end-effector force estimate | 30 Hz\nCalibrated press + 60 g payload model; not a continuous sensor measurement')
    fig.tight_layout();fig.savefig(episode/'end_effector_force.png',dpi=170);plt.close(fig)
    correction_path=episode/'contact_correction.npz'
    if correction_path.exists():
        c=np.load(correction_path)
        fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
        axes[0].plot(t,1000*c['finger_min_z_before'],label='Recorded FK: lowest finger vertex',color='#b74637')
        axes[0].plot(t,1000*c['finger_min_z_after'],label='Contact-constrained FK: lowest finger vertex',color='#146fad')
        axes[0].plot(t,1000*c['plug_top_z'],'k--',label='Estimated plug top')
        axes[0].set_ylabel('World height [mm]');axes[0].legend()
        delta=c['qpos_visual'][:,:6]-c['qpos_recorded'][:,:6]
        for j in range(6):axes[1].plot(t,np.rad2deg(delta[:,j]),label=f'Joint {j+1}')
        axes[1].set_ylabel('IK correction [deg]');axes[1].set_xlabel('Time [s]');axes[1].legend(ncol=3)
        for ax in axes:ax.set_xlim(27,37);ax.grid(alpha=.2)
        fig.suptitle('Contact reconstruction check: raw data preserved; minimum clearance 0.3 mm')
        fig.tight_layout();fig.savefig(episode/'contact_check.png',dpi=150);plt.close(fig)
