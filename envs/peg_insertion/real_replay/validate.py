"""Check actual reconstruction outputs, source fidelity and video synchronization."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import h5py
import numpy as np
import mujoco as mj
from .reconstruct import XML,write_json
from ..paths import recorded_path


def validate(out):
    if (out/'dynamic/report.json').exists():
        from envs.common.expert.validate import validate as validate_physical
        return validate_physical(out/'dynamic',require_success=True)
    report=json.loads((out/"report.json").read_text())
    recording=np.load(out/"reconstruction.npz")
    visual=np.load(out/"visual_states.npz")
    correction=np.load(out/"contact_correction.npz")
    contact=json.loads((out/"contact_report.json").read_text())
    scene=json.loads((out/"scene_report.json").read_text())
    wrench=np.load(out/'end_effector_wrench.npz')
    force_report=json.loads((out/'force_report.json').read_text())
    dynamics=json.loads((out/"dynamics_report.json").read_text())
    with h5py.File(recorded_path(report["source"]),"r") as f:
        q=f["observations/qpos"][:]
        source_equal=bool(np.array_equal(q,recording["qpos"]))
        effort_equal=bool(np.array_equal(f["observations/effort"][:],recording["effort_recorded"]))
    digest=hashlib.sha256()
    with open(recorded_path(report["source"]),"rb") as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b""):digest.update(chunk)
    model=mj.MjModel.from_xml_path(str(XML));data=mj.MjData(model)
    # This pass validates FK, not contact impulses. Skip expensive convex
    # mesh collision broad/narrow phases for each of the 3000 arm samples.
    model.geom_contype[:]=0;model.geom_conaffinity[:]=0
    maximum=0.
    names=visual["link_paths"].tolist()
    for side,offset,key in [("LeftArm",0,"left_base"),("RightArm",7,"right_base")]:
        base=np.asarray(report["layout"][key])
        for i in range(len(q)):
            visual_q=correction['qpos_visual'][i]
            data.qpos[:]=np.r_[visual_q[offset:offset+6],visual_q[offset+6]/2,-visual_q[offset+6]/2]
            mj.mj_kinematics(model,data)
            for j,path in enumerate(names):
                if f"/{side}/" not in path:continue
                body=model.body(path.rsplit("/",1)[-1]).id
                T=np.eye(4);T[:3,:3]=data.xmat[body].reshape(3,3);T[:3,3]=data.xpos[body]
                maximum=max(maximum,float(np.max(np.abs(base@T-visual["link_world"][i,j]))))
    peak=float(recording["force_calibrated_n"].max())
    checks=dict(source_file_hash_unchanged=digest.hexdigest()==report["source_sha256"],
                source_qpos_exact=source_equal,source_effort_exact=effort_equal,
                visual_forward_kinematics=maximum<1e-10,
                correction_keeps_raw_samples=bool(np.array_equal(q,correction['qpos_recorded'])),
                no_press_finger_top_penetration=bool(np.min((correction['finger_min_z_after']-correction['plug_top_z'])[correction['active']])>=-1e-7),
                corrected_joints_within_limits=bool(np.all(correction['qpos_visual'][:,:6]>=model.jnt_range[:6,0]) and np.all(correction['qpos_visual'][:,:6]<=model.jnt_range[:6,1])),
                calibrated_peak=abs(peak-report["target_peak_force_n"])<1e-8,
                forward_dynamics_peak=abs(dynamics["peak_force_n"]-report["target_peak_force_n"])<.2,
                forward_dynamics_tracking=max(dynamics["joint_rmse_rad"])<.005,
                no_rollout_position_resets=dynamics["position_resets_after_initialization"]==0)
    expected_payload=.060*(np.array([0,0,-9.80665])-wrench['com_acceleration_m_s2'])*wrench['payload_load_fraction'][:,None]
    checks['payload_mass_60g']=abs(float(wrench['plug_mass_kg'])-.060)<1e-12
    checks['payload_newton_force_balance']=bool(np.max(np.abs(expected_payload-wrench['payload_force_world_n']))<1e-12)
    checks['signed_force_component_sum']=bool(np.max(np.abs(wrench['force_world_n']-wrench['payload_force_world_n']-wrench['press_force_world_n']))<1e-12)
    checks['positive_press_negative_carry']=bool(wrench['force_world_n'][:,2].min()<-.5 and abs(wrench['force_world_n'][:,2].max()-41.7)<1e-10)
    metadata={}
    for name in ['comparison.mp4','third_person.mp4']:
        video=out/name
        if not video.exists():
            checks[name+'_exists']=False
            continue
        result=subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
                               "-count_frames","-show_entries",
                               "stream=nb_read_frames,r_frame_rate,duration,width,height",
                               "-of","json",str(video)],check=True,capture_output=True,text=True)
        meta=json.loads(result.stdout)["streams"][0]
        metadata[name]=meta
        rendered=json.loads((out/"render_report.json").read_text())
        checks[name+"_frame_count"]=int(meta["nb_read_frames"])==len(rendered["frames"])==len(q)
        checks[name+"_duration"]=abs(float(meta["duration"])-len(q)/report["fps"])<.05
        checks[name+"_consecutive_source_frames"]=rendered['frames']==list(range(len(q)))
    if metadata:
        from envs.peg_insertion.paths import ENVIRONMENTS, CONFIG
        cfg=json.loads((CONFIG).read_text())
        checks['third_person_matches_view_sh']=bool(np.allclose(
            rendered['third_person_world_from_usd_camera'],
            cfg['overview']['world_from_usd_camera'],atol=1e-12,rtol=0))
        checks['third_person_optics_match_view_sh']=all(abs(value-cfg['overview'][key])<1e-6
            for key,value in rendered['third_person_optics'].items())
    from .refine import table_transform
    table,_=table_transform(report)
    camera=np.linalg.inv(report['camera']['world_from_opencv_camera']);K=np.asarray(report['camera']['intrinsics'])
    corners=np.array([[-.5,.3,.77,1],[.5,.3,.77,1]])@table.T@camera.T
    pix=corners[:,:3]@K.T;pix=pix[:,:2]/pix[:,2:]
    edge_error=float(np.max(np.abs(pix[:,1]-(213+3*pix[:,0]/640))))
    center=np.array([0,.3,.77,1])@table.T@camera.T
    center_uv=K@center[:3];center_uv=center_uv[:2]/center_uv[2]
    center_error=float(abs(center_uv[1]-(213+3*center_uv[0]/640)))
    checks['table_original_orientation']=bool(np.allclose(table[:3,:3],np.eye(3),atol=1e-12))
    checks['table_rear_edge_center_alignment']=center_error<.05
    texture=recorded_path(scene['tabletop_texture'])
    checks['uses_supplied_tabletop_texture']=texture.exists() and recorded_path(rendered['tabletop_texture']).resolve()==texture.resolve()
    checks['supplied_texture_unchanged']=hashlib.sha256(texture.read_bytes()).hexdigest()==scene['tabletop_texture_sha256']
    checks['rendered_table_original_orientation']=bool(np.allclose(np.array(rendered['table_world_from_local'])[:3,:3],np.eye(3),atol=1e-12))
    # Measure frame-to-frame flicker on stationary, unoccluded tabletop in
    # the opening two seconds. Same crop/count/decoder for old and new video.
    baseline_path=out/'noise_baseline.json'
    if baseline_path.exists():
        noise={}
        for name,old in json.loads(baseline_path.read_text()).items():
            x,y,w,h=old['roi_xywh']
            decoded=subprocess.run(['ffmpeg','-v','error','-i',str(out/name),
                '-frames:v',str(old['frames']),'-vf',f'crop={w}:{h}:{x}:{y}',
                '-f','rawvideo','-pix_fmt','rgb24','-'],check=True,capture_output=True).stdout
            patches=np.frombuffer(decoded,np.uint8).reshape(-1,h,w,3).astype(float)
            temporal=float(patches.std(axis=0).mean())
            adjacent=float(np.abs(np.diff(patches,axis=0)).mean())
            noise[name]=dict(roi_xywh=old['roi_xywh'],frames=len(patches),
                previous_temporal_std_rgb=old['mean_temporal_std_rgb'],
                temporal_std_rgb=temporal,adjacent_abs_rgb=adjacent,
                temporal_std_reduction_fraction=1-temporal/old['mean_temporal_std_rgb'])
            checks[name+'_lower_static_flicker']=temporal<old['mean_temporal_std_rgb']
        write_json(out/'noise_report.json',noise)
    result=dict(checks=checks,all_passed=all(checks.values()),
                maximum_visual_matrix_error=maximum,video=metadata,
                table_edge_error_px=edge_error,table_edge_center_error_px=center_error,contact=contact,
                note="Geometric reconstruction checks; no independently measured full wrench or full insertion collision dynamics")
    write_json(out/"validation.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dynamic=np.load(out/"dynamics.npz")
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    axes[0].plot(recording["time_s"],recording["force_calibrated_n"],label="Identified reference force")
    axes[0].plot(dynamic["time_s"],dynamic["force_n"],"--",label="Forward-integrated contact force")
    axes[0].axhline(report["target_peak_force_n"],ls=":",color="k",label="User-provided calibration peak")
    axes[0].set_ylabel("Normal force [N]");axes[0].legend();axes[0].grid(alpha=.2)
    sampled=dynamic["sampled_qpos"][:,:6];time=recording["time_s"][:len(sampled)]
    error=sampled-recording["qpos"][:len(sampled),:6]
    for j in range(6):axes[1].plot(time,1000*error[:,j],label=f"Joint {j+1}",lw=.8)
    axes[1].set_ylabel("Tracking error [mrad]");axes[1].set_xlabel("Time [s]")
    axes[1].legend(ncol=3);axes[1].grid(alpha=.2)
    fig.suptitle("Reduced dynamics check: imposed calibration peak, no position resets")
    fig.tight_layout();fig.savefig(out/"dynamics_check.png",dpi=150);plt.close(fig)
    lines=["# episode_0 复现结果", "",
           f"共 {report['frame_count']} 帧，{report['fps']:g} Hz，{report['duration_s']:g} 秒。",
           "原始 qpos 和 SDK 电流估计力矩逐值保留，未修改输入 HDF5。", "",
           "[原视频 / Isaac 同步对照](comparison.mp4) · [view.sh 默认第三视角](third_person.mp4) · [全过程末端按压力曲线](end_effector_force.png) · [曲线 CSV](end_effector_force.csv) · [接触修正核对图](contact_check.png)", "",
           "## 结果", "",
           f"- 连续动力学峰值：{dynamics['peak_force_n']:.6f} N；用户标定值：{report['target_peak_force_n']:.3f} N。",
           f"- 连续动力学关节 RMS 跟踪误差最大值：{max(dynamics['joint_rmse_rad']):.6f} rad。",
           "- 末端力符号：环境/插头作用于末端，世界 +Z 向上；静止抓持 60 g 插头约 −0.5884 N，按压峰值 +41.7 N。",
           f"- 搬运段负载惯性力峰值 {force_report['peak_payload_inertial_n']:.6f} N，向心项峰值 {force_report['peak_centripetal_contribution_n']:.6f} N。质心取插头几何中心。",
           f"- 相机/物体标记重投影 RMS 误差：{report['camera']['reprojection_rmse_px']:.3f} 像素。",
           f"- 修复按压穿模：原最大指尖/插头顶面重叠 {contact['maximum_original_penetration_m']*1000:.2f} mm，修正后最小间隙 {contact['minimum_press_clearance_m']*1000:.2f} mm。",
           f"- 接触约束 IK 最大关节修正 {contact['maximum_joint_correction_rad']:.5f} rad；原始 qpos 单独保留，修正见 contact_correction.npz。",
           f"- 桌体恢复原始零偏航，仅平移 {scene['table']['translation_m']} m；后缘中心误差 {center_error:.3f} px，端点最大误差 {edge_error:.3f} px。",
           "- 桌面直接使用用户提供的 texture-tabletop.png 和原始 UV，保留污渍与磨损，不再用录像修补纹理覆盖。",
           "- Isaac 画面使用接触约束后的关节角；连续力学核对仍使用原始记录和简化接触模型，与几何修正分开报告。", "",
           "| 左臂关节（从 1 开始） | 全程 SDK 力矩 RMS 误差 / N·m | 按压段误差 / N·m |",
           "| --- | ---: | ---: |"]
    for j in range(6):
        lines.append(f"| {j+1} | {report['effort_rmse_all'][j]:.4f} | {report['effort_rmse_press'][j]:.4f} |")
    lines += ["", "## 估计位置", "", "仿真世界坐标，单位 m；绝对桌面高度 0.77 m 是坐标约定。", "",
              "| 对象 | x | y | z |", "| --- | ---: | ---: | ---: |"]
    for name,key in [("托架","holder_translation_m"),("插排","socket_translation_m"),("目标插槽","goal_translation_m")]:
        x,y,z=report["layout"][key];lines.append(f"| {name} | {x:.5f} | {y:.5f} | {z:.5f} |")
    lines += ["", "## 解释边界", "",
              "41.7 N 是模型标定输入，不是此数据中独立测得的连续力曲线。峰值吻合只说明标定和数值积分一致。",
              "全过程图为有符号 Fx、Fy、Fz：搬运时计入 60 g 负载重力、平动、切向与向心惯性，按压时为标定的法向分量。未接触时模型设为零，不意味着已测得总末端力为零。线缆拉力、冲击和额外侧向接触尚未辨识。",
              "SDK 力矩由电流估计，包含重力、惯性、摩擦与接触，不能直接视为外力矩。夹爪 SDK N·m 未转换为夹持力 N。",
              "插头运动、物体布局、接触参数为估计；相机畸变、完整插脚碰撞、抓持滑移、线缆张力尚未辨识。因此是可运行的近似复现，不能声称完整物理状态一模一样。", "",
              f"校验结果：{'全部通过' if result['all_passed'] else '存在失败'}。详见 [validation.json](validation.json)、[report.json](report.json) 和 [dynamics_report.json](dynamics_report.json)。", ""]
    (out/"result.md").write_text("\n".join(lines))
    print(json.dumps(result,indent=2))
    if not result["all_passed"]:raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("episode",type=Path)
    validate(p.parse_args().episode)


if __name__=="__main__":main()
