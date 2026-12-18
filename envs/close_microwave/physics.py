"""Actual PhysX hinge/latch smoke check; fixed-base torque fixture."""
import json
import math
from pathlib import Path
import numpy as np


def run(output, cfg, app):
    import omni.usd
    from pxr import PhysxSchema
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.experimental.utils.backend import use_backend
    from isaacsim.core.simulation_manager import SimulationManager as SM
    import isaacsim.core.experimental.utils.app as app_utils
    from .scene import build, MICROWAVE
    from .mechanism import DoorState, ClosingController, hook_insertion, entry_angle, mesh_plane_entry_angle

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stage = build(output / 'physics.usda', cfg)
    from envs.common.physics.runtime import apply_body_properties
    from envs.common.physics.microwave import load_profile
    apply_body_properties(stage,MICROWAVE,load_profile(cfg),{'body':'body','door':'door_hinge'})
    stage.GetPrimAtPath('/World/Robot').SetActive(False)
    PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(1000)
    stage.GetRootLayer().Save()
    omni.usd.get_context().open_stage(str(output / 'physics.usda'))
    art = Articulation(MICROWAVE + '/FixedBase')
    SM.enable_fabric(True)
    dt = .001
    SM.set_physics_dt(dt)
    app_utils.play(commit=True)
    for _ in range(8):
        app.update()
    names = list(art.dof_names)
    door = names.index('door_hinge_joint')
    button = names.index('button_joint')
    state = DoorState(cfg)
    controller = ClosingController(state.profile)
    samples = []
    with use_backend('tensor', raise_on_fallback=True):
        q = np.zeros((1, len(names)))
        q[0, door] = math.radians(cfg['door']['initial_deg'])
        art.set_dof_positions(q)
        art.set_dof_velocities(np.zeros_like(q))
        SM.get_physics_simulation_view().update_articulations_kinematic()
        initial = math.degrees(float(art.get_dof_positions().numpy()[0, door]))
        max_steps = 5000 + round(cfg['latch']['press_timeout_s'] / dt)
        for step in range(max_steps):
            q = art.get_dof_positions().numpy()[0]
            v = art.get_dof_velocities().numpy()[0]
            angle, speed = float(q[door]), float(v[door])
            passive = state.update(angle, speed, dt)
            # Drive towards the stop first, then close; no further position writes.
            opening = step < 5000
            external = .35 if opening else controller.effort(angle, speed, dt, state.latched)
            efforts = np.zeros((1, len(names)))
            efforts[0, door] = passive + external
            efforts[0, button] = -120 * q[button] - 2 * v[button]
            art.set_dof_efforts(efforts)
            SM.step(update_fabric=True)
            depth, _ = hook_insertion(angle, state.profile)
            samples.append([step * dt, angle, speed, external, passive, int(state.latched), depth])
            if step % 5000 == 0:
                print(f'PHYSICS {step}/{max_steps} angle={math.degrees(angle):.3f} deg', flush=True)
            if not opening and state.success:
                break
    a = np.asarray(samples)
    # Equivalent remote-edge wrench: local +Y closes a door opened about -Z.
    yaw = math.radians(cfg['layout']['microwave_yaw_deg']) - a[:, 1]
    edge_force = -a[:, 3] / state.profile['door']['lever_arm_m']
    world_normal = np.column_stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(a))])
    np.savez_compressed(output / 'trajectory.npz', samples=a,
                        equivalent_edge_force_world_n=edge_force[:, None] * world_normal,
                        edge_normal_world=world_normal)
    maximum = float(np.rad2deg(a[:, 1]).max())
    arm = state.profile['door']['lever_arm_m']
    closing = (a[:, 0] >= 5.) & (a[:, 5] == 0)
    engaged = closing & (a[:, 6] > .001) & (a[:, 1] > math.radians(.2))
    entry = entry_angle(state.profile)
    free = closing & (a[:, 1] > entry + math.radians(cfg['latch']['approach_blend_deg'])) & (a[:, 1] < math.radians(60))
    peak_force = float(np.max(-a[closing, 3]) / arm)
    press_speed = float(np.median(np.abs(a[engaged, 2])) * arm) if engaged.any() else float('inf')
    checks = dict(actual_physx=SM.get_active_physics_engine() == 'physx', finite=bool(np.isfinite(a).all()),
                  initial_90_deg=abs(initial - cfg['door']['initial_deg']) < .01,
                  reaches_upper_limit=abs(maximum - cfg['door']['upper_deg']) < .5,
                  respects_upper_limit=maximum <= cfg['door']['upper_deg'] + .5,
                  closed_and_latched=state.success,
                  final_closed=abs(math.degrees(a[-1, 1])) <= cfg['door']['success_angle_deg'],
                  edge_force_capped=peak_force <= cfg['latch']['peak_edge_force_n'] + 1e-6,
                  peak_near_11_6_n=abs(peak_force - cfg['latch']['peak_edge_force_n']) < .25,
                  engagement_at_10_deg=abs(math.degrees(entry) - 10.) < 1e-6,
                  no_hook_compression_before_engagement=bool(np.all(a[a[:, 1] >= entry, 6] < 1e-10)),
                  hook_insertion_slow=press_speed < cfg['latch']['closing_edge_speed_m_s'] * 1.5,
                  slows_down_near_closure=bool(free.any() and engaged.any() and
                      np.median(np.abs(a[engaged, 2])) < .2 * np.median(np.abs(a[free, 2]))))
    report = dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks,
                  model_name=cfg['model_name'],
                  closing_peak_torque_nm=state.profile['door']['closing_peak_torque_nm'],
                  peak_edge_force_n=peak_force, median_insertion_edge_speed_m_s=press_speed,
                  hook_entry_angle_deg=math.degrees(entry_angle(state.profile)),
                  mesh_plane_entry_angle_deg=math.degrees(mesh_plane_entry_angle(state.profile)),
                  hook_compression_model='Normal tip travel over the user-specified engagement angle, normalized to 17 mm closed compression; not literal mesh overlap',
                  passive_load_cancellation=False,
                  force_convention='11.6 N total closing force normal to the door at its remote 352 mm edge; equivalent generalized torque about -Z is -4.0832 N m',
                  initial_deg=initial, maximum_deg=maximum, final_deg=float(math.degrees(a[-1, 1])),
                  steps=len(a), dt_s=dt, position_initializations=1, native_position_drives=False,
                  scope='Actual fixed-base PhysX torque fixture; not robot contact validation',
                  sample_columns=['time_s', 'door_angle_rad', 'door_velocity_rad_s',
                                  'external_torque_nm', 'passive_torque_nm', 'latched', 'hook_insertion_m'])
    (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        raise RuntimeError('Microwave physics check failed; see validation.json')
