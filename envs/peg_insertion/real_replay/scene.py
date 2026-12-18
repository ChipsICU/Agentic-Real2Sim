"""Author the recorded motion into a standalone Isaac USD composition layer."""
import argparse
import json
import os
import hashlib
from pathlib import Path


def export_reference(episode, cables=True):
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf
    from envs.peg_insertion.scene import build, matrix, transform, ROOT
    from envs.peg_insertion.paths import ENVIRONMENTS, CONFIG
    from .reconstruct import kinematics, write_json
    from .refine import table_transform, constrain_contact, force_artifacts

    report=json.loads((episode/"report.json").read_text())
    data=np.load(episode/"reconstruction.npz")
    layout=report["layout"]; n=len(data["time_s"])
    base=np.asarray(layout["left_base"])
    robot_z=base[2,3]-.9816293209791184
    from envs.common.config import load_task_config
    cfg=load_task_config(CONFIG)
    stage=build(episode/"replay.usda",Path(cfg["table"]),Path(cfg["task"]),
                cfg["overview"],dict(robot_translation_m=[0,-.8,robot_z],robot_yaw_deg=90,
                reference_room=True,task=dict(holder_translation_m=layout["holder_translation_m"],
                socket_translation_m=layout["socket_translation_m"])))
    stage.SetTimeCodesPerSecond(report["fps"]);stage.SetFramesPerSecond(report["fps"])
    stage.SetStartTimeCode(0);stage.SetEndTimeCode(n-1)
    UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath('/World/Task/Plug')).CreateMassAttr(.060)
    table_pose,table_report=table_transform(report)
    transform(stage,"/World/Objects/Table",table_pose,reset=True)
    albedo=UsdShade.Shader.Get(stage,"/World/Lab/Materials/table/diffuseColor")
    texture=Path(cfg['table'])/'model/textures/tabletop_color.png'
    albedo.GetInput('file').Set(Sdf.AssetPath(os.path.relpath(texture,episode)))
    albedo.GetInput('scale').Set(Gf.Vec4f(.23,.23,.23,1))
    albedo.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0,0,0,0))
    surface=UsdShade.Shader.Get(stage,"/World/Lab/Materials/table/Surface")
    surface.GetInput('roughness').DisconnectSource()
    surface.GetInput('roughness').Set(.65)
    surface.CreateInput('useSpecularWorkflow',Sdf.ValueTypeNames.Int).Set(1)
    surface.CreateInput('specularColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.02))
    # build() retains the exact overview configuration used by view.sh.
    from .playback import disable_physics
    disable_physics(stage)
    stage.GetRootLayer().customLayerData={
        **stage.GetRootLayer().customLayerData,
        "replayMode":"Recorded motion with explicit contact-constrained IK correction; see contact_report.json",
        "sourceSha256":report["source_sha256"],
    }
    right=kinematics(data["qpos"][:,7:14],report["fps"])["poses"]
    local=[data["left_body_poses"],right]
    names=data["body_names"].tolist();paths=[];world=[];ops=[]
    for side,poses in zip(["LeftArm","RightArm"],local):
        prefix=ROOT+f"/Lift/{side}/Piper"
        side_base=np.asarray(layout["left_base" if side=="LeftArm" else "right_base"])
        for i,name in enumerate(names):
            if not i:continue
            path=prefix+"/base_link"
            if name!="base_link":
                end=int(name[4:]);path+="".join(f"/link{j}" for j in range(1,min(end,6)+1))
                if end>6:path+=f"/link{end}"
            prim=stage.GetPrimAtPath(path)
            if not prim:raise ValueError(f"Missing robot body {path}")
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.SetResetXformStack(True)
            op=xf.AddTransformOp(opSuffix="recorded")
            arr=side_base@poses[:,i]
            op.Set(Gf.Matrix4d(arr[0].T.tolist()))
            for frame,T in enumerate(arr):op.Set(Gf.Matrix4d(T.T.tolist()),frame)
            paths.append(path);world.append(arr);ops.append(op)
    world=np.stack(world,axis=1)
    # Estimate the rigid grasp once; retain the measured rotations during carry.
    tool_path=ROOT+"/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6"
    hand=world[:,paths.index(tool_path)]
    plug0=np.eye(4);plug0[:3,:3]=Rotation.from_euler("z",180,degrees=True).as_matrix()
    plug0[:3,3]=np.asarray(layout["pickup_top_m"])-[0,0,.04]
    grasp=report["events_frames"]["grasp"];release=report["events_frames"]["release"]
    attach=np.linalg.inv(hand[grasp])@plug0
    plug=np.repeat(plug0[None],n,axis=0)
    plug[grasp:release+1]=hand[grasp:release+1]@attach
    # Only the observed hand is recorded. The post-release object path is an
    # explicit visual estimate, never presented as measured rigid-body state.
    goal=np.asarray(layout["goal_translation_m"])
    contact=report["contact"]
    shallow_top=goal[2]+.04+layout["shallow_depth_above_seated_m"]
    shallow=goal.copy();shallow[2]=shallow_top-.04
    release_pose=plug[release].copy()
    rotations=Slerp([0,1],Rotation.from_matrix([release_pose[:3,:3],plug0[:3,:3]]))
    for i in range(release+1,n):
        s=np.clip((i-release)/55,0,1);s=s*s*(3-2*s)
        plug[i,:3,:3]=rotations(s).as_matrix()
        plug[i,:3,3]=(1-s)*release_pose[:3,3]+s*shallow
        if i>=contact["press_window_frames"][0]:
            # Image evidence indicates only millimetres of seating. Keep this
            # separate from the much larger effective compliance in force fit.
            s=np.clip(data["force_calibrated_n"][i]/report["target_peak_force_n"],0,1)
            z=shallow_top-.04-s*layout["shallow_depth_above_seated_m"]
            plug[i,2,3]=min(plug[i-1,2,3],z)
    xf=UsdGeom.Xformable(stage.GetPrimAtPath("/World/Task/Plug"))
    xf.ClearXformOpOrder();xf.SetResetXformStack(True);op=xf.AddTransformOp(opSuffix="estimated")
    op.Set(Gf.Matrix4d(plug[0].T.tolist()))
    for frame,T in enumerate(plug):op.Set(Gf.Matrix4d(T.T.tolist()),frame)
    world,contact_report=constrain_contact(stage,episode,report,data,paths,world,plug)
    for index,op in enumerate(ops):
        if '/LeftArm/' not in paths[index]:continue
        op.Set(Gf.Matrix4d(world[0,index].T.tolist()))
        for frame,T in enumerate(world[:,index]):op.Set(Gf.Matrix4d(T.T.tolist()),frame)
    stage.GetPrimAtPath("/World/Task/Plug").CreateAttribute(
        "replay:provenance",Sdf.ValueTypeNames.String).Set("Estimated grasp and seating; not recorded object poses")
    camera=UsdGeom.Camera.Define(stage,"/World/RecordedCamera")
    cv=np.asarray(report["camera"]["world_from_opencv_camera"])
    usd=cv@np.diag([1,-1,-1,1])
    transform(stage,str(camera.GetPath()),usd,reset=True)
    K=np.asarray(report["camera"]["intrinsics"]);camera.CreateFocalLengthAttr(30.)
    camera.CreateHorizontalApertureAttr(640*30/K[0,0]);camera.CreateVerticalApertureAttr(480*30/K[1,1])
    camera.CreateHorizontalApertureOffsetAttr((320-K[0,2])*30/K[0,0])
    camera.CreateVerticalApertureOffsetAttr((K[1,2]-240)*30/K[1,1])
    camera.CreateClippingRangeAttr(Gf.Vec2f(.02,100))
    # Runtime renderer recomputes exact cable routes. For timeline playback,
    # author curve points at 5-frame intervals with USD interpolation.
    cable_report={}
    if cables:
        from robots.split_aloha.attachments import CableBindings
        bindings=CableBindings(stage)
        for frame in sorted(set(range(0,n,5))|{n-1}):
            raw=np.concatenate([world[frame,:,:3,3],Rotation.from_matrix(world[frame,:,:3,:3]).as_quat()],axis=1)
            bindings.update(paths,raw)
            for arm in bindings.arms:
                for curve in arm.arm.curves.values():
                    for attr in [curve.GetPointsAttr(),curve.GetExtentAttr()]:
                        value=attr.Get();attr.Set(value,frame)
            if frame%150==0:print(f"CABLE {frame}/{n}",flush=True)
        cable_report=bindings.report()
    stage.GetRootLayer().Save()
    np.savez_compressed(episode/"visual_states.npz",link_paths=paths,
                        link_world=world,plug_world=plug)
    force_artifacts(episode)
    write_json(episode/"scene_report.json",dict(frames=n,scene="replay.usda",
               source_joint_samples_preserved=True,physics_enabled=False,
               contact_correction=contact_report,table=table_report,
               third_person_camera=cfg['overview'],
               plug_mass_kg=.060,signed_force_report='force_report.json',
               tabletop_appearance="User-supplied texture-tabletop.png with original mesh UV; no inpainting or replacement",
               tabletop_texture=str(texture),
               tabletop_texture_sha256=hashlib.sha256(texture.read_bytes()).hexdigest(),
               plug_provenance="Estimated; rigidly follows hand only in grasp interval",
               post_release_top_height_m=shallow_top,cables=cable_report,
               camera_reprojection_rmse_px=report["camera"]["reprojection_rmse_px"]))
    print("SCENE",episode/"replay.usda",flush=True)


def export(episode, cables=True, app=None):
    """Dynamic replay shares the exact insertion model with expert collection."""
    if app is None:
        raise ValueError('Dynamic export requires a running SimulationApp')
    from envs.peg_insertion.config import load_config
    from envs.common.expert.runtime import run_episode
    import copy
    import numpy as np
    cfg=load_config()
    # Geometric identification affects placement, not simulated object motion.
    identified=json.loads((Path(episode)/'report.json').read_text())
    layout=identified['layout']; base=np.asarray(layout['left_base'])
    cfg=copy.deepcopy(cfg)
    cfg['layout']['robot_translation_m']=[0,-.8,float(base[2,3]-.9816293209791184)]
    cfg['layout']['task'].update(holder_translation_m=layout['holder_translation_m'],
                               socket_translation_m=layout['socket_translation_m'])
    return run_episode(app,cfg,Path(episode)/'dynamic',mode='replay',source=Path(identified['source']))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("episode",type=Path)
    p.add_argument("--no-cables",action="store_true")
    p.add_argument('--reference',action='store_true',help='Explicit legacy kinematic reference, not physical replay')
    args=p.parse_args()
    from envs.common.config import REPO
    if args.episode.resolve().is_relative_to(REPO/'data/runs'):
        p.error('Existing runs are protected; use a copied reconstruction under data/validation or the common replay CLI')
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True,"width":640,"height":480,"multi_gpu":False})
    try:
        if args.reference:
            export_reference(args.episode.resolve(),not args.no_cables)
        else:
            export(args.episode.resolve(),not args.no_cables,app=app)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__=="__main__":main()
