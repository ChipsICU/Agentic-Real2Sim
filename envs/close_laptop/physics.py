"""Actual PhysX fixed-base torque test of the source laptop mechanism."""
import json,math
from pathlib import Path
import numpy as np
from .forces import load_profile,passive_torque
from envs.common.physics.hinge import required_hinge_effort


def run(output,cfg,app):
    import os
    import omni.usd
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.experimental.utils.backend import use_backend
    from isaacsim.core.simulation_manager import SimulationManager as SM
    import isaacsim.core.experimental.utils.app as app_utils
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateNew(str(output/'physics.usda'))
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
    root='/World/Laptop';stage.DefinePrim(root,'Xform').GetReferences().AddReference(os.path.relpath(Path(cfg['task'])/'model/scene.usda',output))
    from envs.common.physics.runtime import apply_body_properties
    apply_body_properties(stage,root,load_profile(cfg),{'base':'base','lid':'lid_hinge'})
    stage.GetPrimAtPath(root+'/Physics').SetActive(False)
    scene=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');scene.CreateGravityDirectionAttr((0,0,-1));scene.CreateGravityMagnitudeAttr(9.80665)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(500)
    for name in ('base','lid_hinge'):
        stage.GetPrimAtPath(root+'/'+name+'/CoarseCollision').GetAttribute('physics:collisionEnabled').Set(False)
    stage.SetStartTimeCode(0);stage.SetEndTimeCode(35000);stage.GetRootLayer().Save();omni.usd.get_context().open_stage(str(output/'physics.usda'))
    art=Articulation(root+'/FixedBase');SM.enable_fabric(True);dt=.002;SM.set_physics_dt(dt);app_utils.play(commit=True)
    for _ in range(8):app.update()
    p=load_profile(cfg);I=p['hinge_inertia_kg_m2'];G=p['effective_even_load_nm']['nominal'];mu=p['effective_odd_resistance_nm']['nominal']
    samples=[];phase=1;hold=0.;initializations=0;target=math.radians(105);ramp=.25;vmax=.18
    with use_backend('tensor',raise_on_fallback=True):
        art.set_dof_positions(np.zeros((1,1)));art.set_dof_velocities(np.zeros((1,1)));initializations+=1
        SM.get_physics_simulation_view().update_articulations_kinematic()
        for step in range(35000):
            q=float(art.get_dof_positions().numpy()[0,0]);v=float(art.get_dof_velocities().numpy()[0,0])
            distance=(target-q) if phase==1 else q
            desired=phase*min(vmax,math.sqrt(max(0.,2*ramp*distance)))
            acceleration=float(np.clip((desired-v)/dt,-ramp,ramp))
            moving=distance>math.radians(.03)
            external=required_hinge_effort(acceleration,I,G,mu,phase) if moving else 0.
            passive=passive_torque(q,v,external,dt,p)
            art.set_dof_efforts(np.array([[external+passive]]));SM.step(update_fabric=True)
            samples.append([step*dt,q,v,external,passive,phase,external/p['force_lever_arm_m']])
            if distance<math.radians(.08) and abs(v)<.015:
                hold+=dt
                if hold>.3:
                    if phase==1:phase=-1;hold=0.
                    else:break
            else:hold=0.
            if step%5000==0:print('PHYSICS',step,'angle',math.degrees(q),'phase',phase,flush=True)
    a=np.array(samples);opening=(a[:,5]>0)&(a[:,2]>.12);closing=(a[:,5]<0)&(a[:,2]<-.12)
    normal=np.c_[np.zeros(len(a)),-np.sin(a[:,1]),-np.cos(a[:,1])]
    # Signed normal scalar: opening torque corresponds to negative closing force.
    np.savez_compressed(output/'trajectory.npz',samples=a,equivalent_edge_force_world_n=-a[:,6,None]*normal,edge_normal_world=normal)
    checks={'actual_physx':SM.get_active_physics_engine()=='physx','finite':bool(np.isfinite(a).all()),
            'opens_to_105':abs(np.rad2deg(a[:,1].max())-105)<.3,'closes':abs(np.rad2deg(a[-1,1]))<.3,
            'single_position_initialization':initializations==1,
            'opening_6_n':bool(opening.any() and abs(np.median(a[opening,6])-6)<.15),
            'closing_2_to_3_n':bool(closing.any() and 2<=-np.median(a[closing,6])<=3)}
    checks={k:bool(v) for k,v in checks.items()}
    report={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,
            'steady_opening_force_n':float(np.median(a[opening,6])) if opening.any() else None,
            'steady_closing_force_n':float(-np.median(a[closing,6])) if closing.any() else None,
            'peak_closing_force_n':float(max(0,-a[:,6].min())),'initial_deg':float(np.rad2deg(a[0,1])),
            'max_deg':float(np.rad2deg(a[:,1].max())),'final_deg':float(np.rad2deg(a[-1,1])),
            'dt_s':dt,'samples':len(a),'position_initializations':initializations,
            'columns':['time_s','angle_rad','velocity_rad_s','external_torque_nm','passive_torque_nm','phase','signed_edge_force_n'],
            'phase':'+1 opening, -1 closing','scope':'Actual standalone fixed-base PhysX hinge under controller torque; robot contact not validated',
            'mechanism':'Implicit dry friction; effective even load, with native gravity compensated once',
            'timebase':'Independent fixture; not synchronized to either demonstration',
            'limitations':p['assumptions']}
    (output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True)
    ax[0].plot(a[:,0],np.rad2deg(a[:,1]));ax[0].set_ylabel('Lid angle (deg)')
    ax[1].plot(a[:,0],a[:,6]);ax[1].set_ylabel('Signed edge force (N)')
    ax[2].plot(a[:,0],a[:,2]*.225*1000);ax[2].set_ylabel('Edge speed (mm/s)');ax[2].set_xlabel('Fixture time (s)')
    for x in ax:x.grid(alpha=.3)
    fig.suptitle('Actual PhysX hinge fixture: +opening / -closing');fig.tight_layout();fig.savefig(output/'force_speed.png',dpi=160);plt.close(fig)
    print('PHYSICS_RESULT',json.dumps(report),flush=True)
    if not all(checks.values()):raise RuntimeError('Physics fixture validation failed')
