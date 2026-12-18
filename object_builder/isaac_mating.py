"""Contact-driven rigid connector probes, isolated inside the Isaac worker."""
def run_mating(spec, stage, output, capture, geometry=None, bodies=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import UsdGeom, Usd
    from isaacsim.core.simulation_manager import SimulationManager as SM
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.experimental.utils.backend import use_backend
    from .io_utils import write
    tests=[]
    for test in spec.get('mating_tests',[]):
        body=bodies[test['id']]
        goal=np.asarray(test['seated_m']);initial=np.asarray(test['start_m']);axis=np.asarray(test['axis'])
        travel=float(np.dot(goal-initial,axis))
        scenarios=[('aligned',np.zeros(3),0.,True),('offset',np.array(test['offset_m']),0.,False),
                   ('rotated',np.zeros(3),np.pi/2,False),('repeat',np.zeros(3),0.,True)]
        trials=[]
        mass=next(p['value'] for p in spec['properties'] if p['id']==next(l['mass_property'] for l in spec['links'] if l['id']==test['moving_link']))
        # Use mass-scaled, timestep-stable gains. A fixed large angular damping
        # destabilizes small connector inertias and can falsely look like jamming.
        vertices=np.array([v for r in geometry['meshes'] if r['link']==test['moving_link'] and r['collision']=='convex' for v in r['vertices_m']])
        size=vertices.max(0)-vertices.min(0)
        inertia=mass*np.array([size[1]**2+size[2]**2,size[0]**2+size[2]**2,size[0]**2+size[1]**2])/12
        kp=mass*120**2;kd=mass*2*120
        kp_rot=inertia*60**2;kd_rot=inertia*2*60
        for name,offset,angle,expected in scenarios:
            rotation=Rotation.from_rotvec(axis*angle);xyzw=rotation.as_quat();quat=np.r_[xyzw[3],xyzw[:3]]
            with use_backend('tensor',raise_on_fallback=True):
                body.set_world_poses(positions=(initial+offset)[None],orientations=quat[None])
                body.set_velocities(linear_velocities=np.zeros((1,3)),angular_velocities=np.zeros((1,3)))
            count=int(test['duration_s']*240);history=[];frames=[];hold_image=None
            for step in range(count):
                f=step/max(count-1,1)
                # settle, insert, hold, withdraw, hold. No pose writes here.
                progress=0. if f<.1 else min(1.,(f-.1)/.35) if f<.6 else max(0.,1-(f-.6)/.3)
                target=initial+(goal-initial)*progress+offset
                with use_backend('tensor',raise_on_fallback=True):
                    p,q=body.get_world_poses();v,w=body.get_velocities()
                    pos=p.numpy()[0];ori=q.numpy()[0];vel=v.numpy()[0];omega=w.numpy()[0]
                    error=(rotation*Rotation.from_quat(np.r_[ori[1:],ori[0]]).inv()).as_rotvec()
                    force=np.clip(kp*(target-pos)-kd*vel,-test['max_force_N'],test['max_force_N'])
                    torque=np.clip(kp_rot*error-kd_rot*omega,-.1,.1)
                    body.apply_forces_and_torques_at_pos(forces=force[None],torques=torque[None])
                SM.step(update_fabric=True)
                with use_backend('tensor',raise_on_fallback=True):
                    p,_=body.get_world_poses();pos=p.numpy()[0]
                    contact=body.get_net_contact_forces(dt=1/240).numpy()[0]
                history.append([step,SM.get_num_physics_steps(),SM.get_simulation_time(),progress,*pos,*target,*force,*contact])
                if name=='aligned' and step%12==0:
                    image=f'mating-{test["id"]}-{step:04d}.png'
                    if geometry:
                        from .isaac_cable import update_cables
                        transform=np.eye(4);transform[:3,:3]=rotation.as_matrix();transform[:3,3]=pos
                        update_cables(stage,geometry,{test['moving_link']:transform})
                    capture(image);frames.append(image)
                elif name!='aligned' and step==int(count*.55):
                    if geometry:
                        from .isaac_cable import update_cables
                        transform=np.eye(4);transform[:3,:3]=rotation.as_matrix();transform[:3,3]=pos
                        update_cables(stage,geometry,{test['moving_link']:transform})
                    hold_image=f'mating-{test["id"]}-{name}.png';capture(hold_image)
            rows=np.asarray(history);held=rows[(rows[:,3]>.999)]
            depth=(held[:,4:7]-initial-offset)@axis
            shortfall=float(travel-np.median(depth[-min(60,len(depth)):]))
            return_error=float(np.linalg.norm(rows[-1,4:7]-initial-offset))
            peak=float(np.linalg.norm(rows[:,13:16],axis=1).max())
            passed=bool(np.isfinite(rows).all() and return_error<test['tolerance_m']*2 and
                        (abs(shortfall)<test['tolerance_m'] if expected else shortfall>test['blocked_shortfall_m'] and peak>.05))
            filename=f'mating-{test["id"]}-{name}.json'
            write(output/filename,{'columns':['frame','physics_step','time_s','command_progress','x','y','z','target_x','target_y','target_z','fx','fy','fz','contact_fx','contact_fy','contact_fz'],
                                  'samples':rows.tolist(),'reset':{'position':(initial+offset).tolist(),'quaternion_wxyz':quat.tolist()}})
            trials.append({'id':name,'expected':'INSERT' if expected else 'BLOCK','passed':passed,
                           'shortfall_m':shortfall,'return_error_m':return_error,'peak_contact_N':peak,'trajectory':filename,
                           'hold_image':hold_image})
            if frames:
                from .motion import encode_video
                video=encode_video(output,frames,'mating-'+test['id']+'.mp4',20)
                write(output/('mating-'+test['id']+'-video.json'),video)
        tests.append({'id':test['id'],'requirement':test['requirement'],'passed':all(t['passed'] for t in trials),
                      'trials':trials,'controller':{'linear_kp':kp,'linear_kd':kd,'angular_kp':kp_rot.tolist(),'angular_kd':kd_rot.tolist()},
                      'scope':'PhysX force/torque fixture, estimated geometry and material; no robot or electrical validation'})
    return tests
