"""Run complete replay/expert trials and RGB-D audits without touching data/runs.

Each invocation owns a new directory; failed task trials remain failed even when
their complete trajectories are rendered successfully. No shortened rollouts.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs.common.parallel import completed_jobs, run_process


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def inventory(root):
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    digest.update(block)
            stat = path.stat()
            result[str(path.relative_to(root))] = dict(
                size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest.hexdigest())
    return result


def process(command, log, cpu_threads=4):
    result = run_process(command, log, cwd=REPO, cpu_threads=cpu_threads)
    result['log'] = str(log.relative_to(REPO))
    return result


def inspect_trial(path, task, mode):
    import numpy as np
    report = json.loads((path/'report.json').read_text())
    with np.load(path/'trajectory.npz', allow_pickle=False) as trajectory:
        t = trajectory['time_s']
        checks = dict(finite=all(np.isfinite(trajectory[k]).all() for k in trajectory.files
                                  if trajectory[k].dtype.kind in 'fi'),
                      physics_cadence=bool(len(t)>1 and np.allclose(np.diff(t), 1/240, atol=1e-8)))
        metrics = dict(samples=len(t), last_time_s=float(t[-1]))
        if task == 'peg_insertion' and mode == 'expert':
            checks['autonomous_expert'] = report.get('recording_consumed') is False and report.get('policy_kind')=='scene_state'
            phases = list(dict.fromkeys(trajectory['phase'].tolist()))
            required = ['grasp','lift','shallow_insert','release','clear_plug',
                        'close_for_press','top_press','withdraw','released_settle']
            indices = [phases.index(phase) for phase in required if phase in phases]
            checks['complete_phase_sequence'] = len(indices)==len(required) and indices==sorted(indices)
            metrics.update(phases=phases, peak_contact_n=float(np.linalg.norm(
                trajectory['contact_force'],axis=-1).max()),
                final_delta_m=report.get('final_delta_m'),
                final_rotation_error_rad=report.get('final_rotation_error_rad'),
                max_press_force_n=report.get('max_press_force_n'))
        elif task in ('toolbox', 'computer_plug'):
            from envs.common.expert.validate import validate
            result = validate(path, require_success=True)
            checks.update(result['checks'])
            metrics.update(phases=list(dict.fromkeys(trajectory['phase'].tolist())),
                minimum_coordinate_m=float(trajectory['object_coordinate_m'].min()),
                final_coordinate_m=float(trajectory['object_coordinate_m'][-1]),
                peak_contact_n=float(np.linalg.norm(trajectory['contact_force_world_n'],axis=-1).max()))
        else:
            checks['complete_horizon'] = len(t)==report['planned_physics_steps'] or (mode=='expert' and report.get('checks',{}).get('completed_policy') is True)
            if mode=='replay':
                checks['full_reference'] = bool(report.get('checks',{}).get('full_reference'))
                checks['recorded_replay_agreement']=report.get('replay_validation',{}).get('status')=='PASS'
                metrics['replay_validation']=report.get('replay_validation')
            else:
                checks['autonomous_expert']=report.get('recording_consumed') is False and report.get('policy_kind')=='scene_state'
            contact_key='robot_contact_force_world_n' if 'robot_contact_force_world_n' in trajectory else 'contact_force_world_n'
            metrics['peak_contact_n'] = float(np.linalg.norm(trajectory[contact_key],axis=-1).max())
            if task != 'peg_insertion':
                cfg=report['config']; window=int(np.ceil(cfg['expert']['success_hold_s']*240))
                angle=trajectory['object_angle_rad']; speed=trajectory['object_velocity_rad_s']
                tolerance=np.deg2rad(cfg.get('door',{}).get('success_angle_deg',2.))
                speed_limit=np.deg2rad(cfg.get('door',{}).get('success_speed_deg_s',5.))
                checks['final_closed_and_stationary'] = bool(len(t)>=window and
                    (np.abs(angle[-window:])<tolerance).all() and (np.abs(speed[-window:])<speed_limit).all())
                if task=='close_microwave':
                    checks['final_latched'] = bool(trajectory['object_latched'][-window:].all())
                metrics.update(initial_angle_deg=float(np.rad2deg(angle[0])),
                    minimum_angle_deg=float(np.rad2deg(angle.min())),
                    final_angle_deg=float(np.rad2deg(angle[-1])),
                    final_speed_deg_s=float(np.rad2deg(speed[-1])),
                    maximum_closed_hold_s=report.get('maximum_closed_hold_s'))
    return dict(status=report['status'], checks=checks, metrics=metrics,
        task_checks=report.get('checks',{}), error=report.get('error'),
        physics_fingerprint=report.get('physics_model',{}).get('fingerprint'),
        real_world_validated=False)


def audit_capture(path):
    """Audit diagnostic RGB-D independently of task success."""
    import numpy as np
    import zipfile
    from envs.peg_insertion.expert.videos import VIEWS, probe_video
    report=json.loads((path/'report.json').read_text())
    frames=json.loads((path/'frames.json').read_text())
    manifest=json.loads((path/'videos/manifest.json').read_text())
    settings=json.loads((path/'camera_settings.json').read_text())
    with np.load(path/'trajectory.npz') as trajectory:
        times=trajectory['time_s'].copy()
    indices=np.arange(0,len(times),8) if report.get('simulation_driven') else np.arange(7,len(times),8)
    checks=dict(full_frame_count=len(frames)==len(indices)==manifest['frame_count'],
        failure_status_preserved=manifest['episode_status']==report['status'],
        camera_state_alignment=len(frames)==len(indices) and all(
            row['physics_row']==int(index) and abs(row['time_s']-times[index])<1e-8
            for row,index in zip(frames,indices)),
        rendered_pose_position=report.get('max_render_pose_error_m',float('inf'))<1e-6,
        rendered_pose_rotation=report.get('max_render_rotation_error_rad',float('inf'))<1e-6)
    calibration=[json.loads(line) for line in (path/'calibration.jsonl').read_text().splitlines()]
    checks['calibration']=len(calibration)==len(frames) and all(
        row['index']==i and abs(row['time_s']-frames[i]['time_s'])<1e-8 and
        set(row['world_from_usd_camera'])=={'camera_l','camera_f','camera_r'} and
        all(np.asarray(pose).shape==(4,4) and np.isfinite(pose).all()
            for cameras in row['world_from_usd_camera'].values() for pose in cameras.values())
        for i,row in enumerate(calibration))
    depth_stats={}
    with zipfile.ZipFile(path/'depth.npz') as archive:
        expected={f'{name}_{i:06d}.npy' for name in ('camera_l','camera_f','camera_r') for i in range(len(frames))}
        checks['all_depth_members']=set(archive.namelist())==expected and archive.testzip() is None
        good_depth=True
        for name in ('camera_l','camera_f','camera_r'):
            for index in sorted({0,len(frames)//2,len(frames)-1}):
                with archive.open(f'{name}_{index:06d}.npy') as stream:
                    depth=np.load(stream,allow_pickle=False)
                shape=(settings[name]['depth']['height'],settings[name]['depth']['width'])
                finite=depth[np.isfinite(depth)]
                valid=depth.shape==shape and len(finite)>0 and bool((finite>0).all())
                good_depth=good_depth and valid
                depth_stats[f'{name}_{index}']=dict(shape=list(depth.shape),
                    finite_fraction=float(np.isfinite(depth).mean()),
                    minimum_m=float(finite.min()) if len(finite) else None,
                    maximum_m=float(finite.max()) if len(finite) else None)
        checks['sampled_depth_values']=good_depth
    for name,size in VIEWS.items():
        info=probe_video(path/'videos'/f'{name}.mp4')
        checks[name+'_video']=int(info['nb_read_frames'])==len(indices) and (
            info['width'],info['height'])==size and info['r_frame_rate']=='30/1'
    result=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,
        frames=len(frames),depth_samples=depth_stats,
        scope='Complete captured trajectory and render integrity; no claim of real-world alignment')
    write_json(path/'capture_validation.json',result)
    return result


def summarize(out):
    summary=json.loads((out/'summary.json').read_text())
    rows=[]
    for trial in summary['trials']:
        path=REPO/trial['output']
        retry_path=out/(trial['name']+'_retry.json')
        if retry_path.is_file():
            trial.setdefault('initial_attempt_processes',dict(
                physics=trial['physics_process'],render=trial.get('render_process')))
            trial['retry_record']=str(retry_path.relative_to(REPO))
            for process_record in json.loads(retry_path.read_text()):
                trial[process_record['phase']+'_process']=process_record
        try:
            trial['audit']=inspect_trial(path,trial['task'],trial['mode'])
        except Exception as error:
            trial['audit']=dict(status='ERROR',error=trial.get('diagnostic_error') or f'{type(error).__name__}: {error}')
        if summary.get('physics_only'):
            trial['capture_validation']=dict(status='NOT_REQUESTED',
                reason='Physics-only run; RGB-D has not been validated')
        else:
            try:
                trial['capture_validation']=audit_capture(path)
            except Exception as error:
                trial['capture_validation']=dict(status='FAIL',error=f'{type(error).__name__}: {error}')
        task_pass=(trial.get('physics_process',{}).get('returncode')==0 and
            (trial['mode']!='replay' or trial.get('identification_status')=='PASS') and
            trial.get('validation',{}).get('status')=='PASS' and
            all(trial['audit'].get('checks',{'missing':False}).values()))
        capture_pass=trial['capture_validation']['status']=='PASS'
        trial['task_passed']=task_pass
        trial['passed']=task_pass and (summary.get('physics_only',False) or capture_pass)
        audit=trial.get('audit',{}); metrics=audit.get('metrics',{})
        failed=[key for key,value in audit.get('task_checks',{}).items() if not value]
        failed += [key for key,value in audit.get('checks',{}).items() if not value]
        if trial['mode']=='replay' and trial.get('identification_status')!='PASS':
            failed.append('parameter_identification: '+(trial.get('identification_reason') or trial.get('identification_status','missing')))
        reason=audit.get('error') or ', '.join(dict.fromkeys(failed)) or '—'
        rows.append(f"| {trial['name']} | {'PASS' if task_pass else 'FAIL'} | {trial['capture_validation']['status']} | {metrics.get('samples','—')} | {reason} |")
    before=json.loads((out/'runs_before.json').read_text()); after=inventory(REPO/'data/runs')
    write_json(out/'runs_after.json',after)
    summary['runs_unchanged']=before==after
    summary['runs_changed_paths']=[name for name in sorted(before.keys()|after.keys()) if before.get(name)!=after.get(name)]
    planned=len(json.loads((out/'plan.json').read_text())['cases'])
    summary['planned_trials']=planned
    summary['attempted_trials']=len(summary['trials'])
    summary['reported_trials']=sum(t.get('audit',{}).get('status') in ('SUCCESS','FAILED') for t in summary['trials'])
    summary['completed_trials']=sum(t.get('audit',{}).get('checks',{}).get(
        'complete_phase_sequence',t.get('audit',{}).get('checks',{}).get('complete_horizon',False))
        for t in summary['trials'])
    summary['task_passes']=sum(t['task_passed'] for t in summary['trials'])
    summary['capture_passes']=sum(t['capture_validation']['status']=='PASS' for t in summary['trials'])
    summary['captured_frames']=sum(t['capture_validation'].get('frames',0) for t in summary['trials'])
    summary['validation_scope']='physics_only' if summary.get('physics_only') else 'physics_and_rgbd'
    summary['status']='PASS' if len(summary['trials'])==planned and all(t['passed'] for t in summary['trials']) and before==after else 'FAIL'
    write_json(out/'summary.json',summary)
    text='# 完整任务验证\n\n专家根据当前物体状态生成动作；replay 先做视频/机器人重建及参数选择，再比较完整动态轨迹与视觉观测。每个配置一个种子，不代表跨布局成功率。\n\n'
    text+='| 流程 | 任务 | RGB-D / 轨迹对齐 | 物理采样数 | 失败原因 |\n| --- | --- | --- | --- | --- |\n'+'\n'.join(rows)
    text+=f"\n\n`data/runs` 前后内容、大小和修改时间一致：**{summary['runs_unchanged']}**。\n"
    text+=f"\n已尝试 {summary['attempted_trials']}/{planned} 条流程，生成动态轨迹 {summary['reported_trials']}/{planned}，其中完整执行 {summary['completed_trials']}/{planned}；任务通过 {summary['task_passes']}/{planned}；已保存轨迹的全部 RGB-D 通过 {summary['capture_passes']}/{planned}。RGB-D 完整不代表失败试验执行到了源视频结尾。\n"
    if summary.get('physics_only'):
        text+='\n本轮为完整物理任务验证，未生成完整 RGB-D。保存了每一帧的场景状态，可独立离线渲染；不能把本轮当作视觉验收通过。\n'
    text+='\n结果详见 `summary.json`、各任务报告和 replay 的 `identification.json` / `replay_validation.json`。失败和缺少的证据保持失败，不升级为正式采集数据。\n'
    (out/'RESULTS.md').write_text(text)
    return summary


def visual_evidence(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    summary=json.loads((out/'summary.json').read_text())
    evidence=out/'evidence'; evidence.mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,3,figsize=(16,11),constrained_layout=True)
    for ax,trial in zip(axes.flat,summary['trials']):
        path=REPO/trial['output']
        if not (path/'trajectory.npz').is_file():
            ax.set_title(trial['name']+' (no trajectory)'); continue
        with np.load(path/'trajectory.npz') as data:
            t=data['time_s']; report=json.loads((path/'report.json').read_text())
            if 'plug_position' in data:
                y=(data['plug_position'][:,2]-report['goal_m'][2])*1000
                force=np.linalg.norm(data['contact_force'][:,1:3].sum(axis=1),axis=1)
                label='plug height above seat (mm)'
            elif trial['task']=='peg_insertion':
                y=data['object_angle_rad']*1000
                key='robot_contact_force_world_n' if 'robot_contact_force_world_n' in data else 'contact_force_world_n'
                force=np.linalg.norm(data[key],axis=1)
                label='plug height above seat (mm)'
            elif trial['task'] in ('toolbox', 'computer_plug'):
                y=data['object_coordinate_m']*1000
                force=np.linalg.norm(data['contact_force_world_n'],axis=1)
                label='mechanism coordinate (mm)'
            else:
                y=np.rad2deg(data['object_angle_rad'])
                force=np.linalg.norm(data['contact_force_world_n'],axis=1)
                label='hinge angle (deg)'
            ax.plot(t,y,color='tab:blue',linewidth=1); ax.set_ylabel(label,color='tab:blue')
            other=ax.twinx(); other.plot(t,force,color='tab:orange',linewidth=.7,alpha=.65)
            other.set_ylabel('contact force (N)',color='tab:orange'); other.set_ylim(bottom=0)
            ax.set_xlabel('time (s)'); ax.grid(alpha=.2)
            ax.set_title(trial['name']+' | '+('PASS' if trial.get('passed') else 'FAIL'),fontsize=9)
        if not (path/'videos/manifest.json').is_file(): continue
        manifest=json.loads((path/'videos/manifest.json').read_text()); n=manifest['frame_count']
        selected=sorted(set(np.linspace(0,n-1,5,dtype=int).tolist()))
        folder=evidence/trial['name']; folder.mkdir(exist_ok=True)
        replay=trial['mode']=='replay'
        sheet=Image.new('RGB',(320*len(selected),260*(3 if replay else 2)),'white'); draw=ImageDraw.Draw(sheet)
        for row,view in enumerate(('overview','camera_f')):
            selection='+'.join(f'eq(n\\,{i})' for i in selected)
            command=['ffmpeg','-y','-v','error','-i',str(path/'videos'/f'{view}.mp4'),
                     '-vf',f'select={selection}','-fps_mode','vfr',
                     '-frames:v',str(len(selected)),str(folder/f'{view}_%02d.png')]
            subprocess.run(command,check=True)
            for column,index in enumerate(selected):
                image=Image.open(folder/f'{view}_{column+1:02d}.png').convert('RGB')
                image.thumbnail((320,240))
                sheet.paste(image,(column*320,row*260))
                draw.text((column*320+4,row*260+242),f'SIM {view} frame={index} t={index/30:.2f}s',fill='black')
        if replay:
            import h5py
            report=json.loads((path/'report.json').read_text())
            with np.load(path/'visual_states.npz') as states,h5py.File(report['source'],'r') as source:
                for column,index in enumerate(selected):
                    frame=int(round(states['source_frame'][index]))
                    real=Image.fromarray(source['observations/images/cam_high'][frame])
                    real.thumbnail((320,240));sheet.paste(real,(column*320,520))
                    draw.text((column*320+4,762),f'REAL cam_high source frame={frame}',fill='black')
        sheet.save(folder/'contact_sheet.jpg',quality=92)
    fig.savefig(evidence/'task_traces.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--physics-only',action='store_true',help='Complete physics trials; leave RGB-D audit explicitly unverified')
    p.add_argument('--summarize',action='store_true',help='Re-audit an existing completed suite and write RESULTS.md')
    p.add_argument('--visual-evidence',action='store_true',help='Export physical plots and sampled video contact sheets')
    p.add_argument('--workers',type=int,default=2,help='Maximum concurrent simulator processes (default: 2)')
    p.add_argument('--cpu-threads',type=int,default=4,help='CPU threads per simulator (default: 4)')
    p.add_argument('--tasks',nargs='+',choices=['peg_insertion','close_microwave','close_laptop','toolbox','computer_plug'])
    p.add_argument('--modes',nargs='+',choices=['expert','replay'])
    args=p.parse_args()
    if args.workers < 1 or args.cpu_threads < 1: p.error('workers and cpu-threads must be positive')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=(args.output or REPO/'data/validation'/f'task_validation_{stamp}').resolve()
    if not out.is_relative_to(REPO/'data/validation'):
        p.error('Full task diagnostics must stay under data/validation')
    if args.summarize:
        if args.output is None: p.error('--summarize requires --output')
        summary=summarize(out)
        if args.visual_evidence: visual_evidence(out)
        print('VALIDATION_RESULT',summary['status'],'runs_unchanged',summary['runs_unchanged'])
        return 0 if summary['status']=='PASS' else 1
    out.mkdir(parents=True,exist_ok=False)
    print('VALIDATION_OUTPUT',out,flush=True)
    before=inventory(REPO/'data/runs')
    write_json(out/'runs_before.json',before)
    wrapper=REPO/'scripts/python.sh'
    cases=[('toolbox','expert','left'),('computer_plug','expert','left'),
           ('peg_insertion','expert','LeftArm'),('peg_insertion','expert','RightArm'),
           ('close_microwave','expert','left'),('close_laptop','expert','left'),
           ('close_laptop','expert','right'),('peg_insertion','replay',None),
           ('close_microwave','replay','left'),('close_laptop','replay','left'),
           ('close_laptop','replay','right')]
    cases=[case for case in cases if (not args.tasks or case[0] in args.tasks)
           and (not args.modes or case[1] in args.modes)]
    if not cases:
        p.error('No configured cases match these task/mode choices; imported tasks provide autonomous experts only')
    case_workers=min(args.workers,len(cases))
    replay_workers=max(1,args.workers//case_workers)
    # Preserve the previously identified real peg placement in a new config.
    peg=json.loads((REPO/'env_cfg/peg_insertion.json').read_text())
    peg['task']=str(REPO/'assets/tasks/peg_insertion')
    peg['environment']['table']=str(REPO/'assets/environments/workbench')
    peg['replay']['source']=str(REPO/'data/real/peg_insertion/data/episode_0.hdf5')
    reference=REPO/'data/runs/peg_insertion/report.json'
    if reference.is_file():
        layout=json.loads(reference.read_text())['layout']
        peg['layout']['robot_translation_m']=[0,-.8,layout['left_base'][2][3]-.9816293209791184]
        for key in ('holder_translation_m','socket_translation_m'):
            peg['layout']['task'][key]=layout[key]
    write_json(out/'peg_replay_config.json',peg)
    summary=dict(status='RUNNING', scope='Complete configured simulated task trials; not real-world calibration',
                 output=str(out), trials=[], runs_unchanged=True, real_world_validated=False,physics_only=args.physics_only)
    write_json(out/'plan.json',dict(cases=cases, truncated=False, render_all_frames=not args.physics_only,
        peg_replay_placement_source=str(reference), seed=20261202,
        workers=args.workers,cpu_threads=args.cpu_threads,replay_workers=replay_workers))
    write_json(out/'summary.json',summary)
    def run_case(job):
        index,(task,mode,variant)=job
        name=f'{task}_{mode}'+(f'_{variant}' if variant else '')
        path=out/name
        trial=dict(name=name,task=task,mode=mode,variant=variant,output=str(path.relative_to(REPO)))
        command=[wrapper,'-m','envs.common.expert.episode','--task',task,'--mode',mode,
                 '--seed','20261202','--output',path,
                 '--workers',str(replay_workers),'--cpu-threads',str(args.cpu_threads)]
        if variant: command+=['--variant',variant]
        if task=='peg_insertion' and mode=='replay': command+=['--config',out/'peg_replay_config.json']
        print('PHYSICS',index+1,'/',len(cases),name,flush=True)
        trial['physics_process']=process(command,out/f'{name}_physics.log',args.cpu_threads)
        if mode=='replay' and (path/'identification.json').is_file():
            identified=json.loads((path/'identification.json').read_text())
            trial['identification']=str((path/'identification.json').relative_to(REPO))
            trial['identification_status']=identified['status']
            trial['identification_reason']=identified.get('reason')
            if identified.get('selected_trial') or identified.get('diagnostic_trial'):
                from envs.common.expert.interface import resolve_replay_output
                try:
                    path=resolve_replay_output(path)
                except ValueError as error:
                    trial['diagnostic_error']=str(error)
                    path=path/(identified.get('selected_trial') or identified['diagnostic_trial'])
                trial['output']=str(path.relative_to(REPO))
        try:
            trial['audit']=inspect_trial(path,task,mode)
        except Exception as error:
            trial['audit']=dict(status='ERROR',error=f'{type(error).__name__}: {error}')
        saved=path/('render_states.npz' if task=='peg_insertion' and mode=='expert' else 'visual_states.npz')
        if saved.is_file() and not args.physics_only:
            renderer='envs.peg_insertion.expert.render_episode' if task=='peg_insertion' and mode=='expert' else 'envs.common.expert.render'
            command=[wrapper,'-m',renderer,path]
            if renderer.endswith('render_episode'): command+=['--diagnostic-failure']
            print('RENDER',name,flush=True)
            trial['render_process']=process(command,out/f'{name}_render.log',args.cpu_threads)
        try:
            if task=='peg_insertion' and mode=='expert':
                from envs.peg_insertion.expert.validate import validate
                trial['validation']=validate(path)
            else:
                from envs.common.expert.validate import validate
                trial['validation']=validate(path,require_success=True)
        except Exception as error:
            trial['validation']=dict(status='FAIL',error=f'{type(error).__name__}: {error}')
        trial['passed']=(trial['physics_process']['returncode']==0 and
            (mode!='replay' or trial.get('identification_status')=='PASS') and
            (args.physics_only or trial.get('render_process',{}).get('returncode')==0) and
            trial['validation']['status']=='PASS' and
            all(trial['audit'].get('checks',{'missing':False}).values()))
        print('TRIAL_RESULT',name,'PASS' if trial['passed'] else 'FAIL',flush=True)
        return trial
    try:
        completed={}
        for index,trial in completed_jobs(run_case,list(enumerate(cases)),case_workers):
            completed[index]=trial
            summary['trials']=[completed[i] for i in sorted(completed)]
            write_json(out/'summary.json',summary)
    finally:
        after=inventory(REPO/'data/runs'); write_json(out/'runs_after.json',after)
        summary['runs_unchanged']=before==after
        summary['runs_changed_paths']=[name for name in sorted(before.keys()|after.keys()) if before.get(name)!=after.get(name)]
        summary['status']='PASS' if (len(summary['trials'])==len(cases) and
            all(t.get('passed',False) for t in summary['trials']) and before==after) else 'FAIL'
        write_json(out/'summary.json',summary)
        print('VALIDATION_RESULT',summary['status'],'runs_unchanged',summary['runs_unchanged'],flush=True)
    summary=summarize(out)
    if args.visual_evidence: visual_evidence(out)
    return 0 if summary['status']=='PASS' else 1


if __name__=='__main__': raise SystemExit(main())
