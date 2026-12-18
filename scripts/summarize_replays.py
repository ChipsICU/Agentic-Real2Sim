"""Write an honest replay index from selected reports and all trial metrics."""
import argparse
import csv
import html
from datetime import datetime, timezone
import json
from pathlib import Path


def summarize(root, selected):
    cases = {}
    previews = {}
    for manifest in (root / 'render_quality').glob('*_720p/manifest.json'):
        preview = json.loads(manifest.read_text())
        if preview.get('episode') and preview.get('subframes', 0) >= 32:
            previews[Path(preview['episode']).name] = manifest.parent
    for name, folder in selected.items():
        path = root / folder
        report = json.loads((path / 'report.json').read_text())
        validation = report.get('replay_validation', {})
        videos = path / 'videos/manifest.json'
        cases[name] = dict(
            episode=folder, status=report['status'], frames=report['frames'],
            checks=report['checks'], validation=validation,
            videos=json.loads(videos.read_text()) if videos.exists() else None,
        )
        preview = previews.get(path.name)
        if not cases[name]['videos'] and preview and all(
            (preview / file).is_file() for file in ('overview.mp4', 'source_comparison.mp4')
        ):
            cases[name]['preview'] = preview.relative_to(root).as_posix()
    required = {'close_microwave', 'close_laptop_left', 'close_laptop_right', 'peg_insertion'}
    status = dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                  request_complete=set(cases) == required and all(
                      c['status'] == 'SUCCESS' and c['validation'].get('status') == 'PASS'
                      and c['videos'] and c['videos'].get('full_source_duration')
                      and c['videos'].get('validation') == 'PASS'
                      and c['videos'].get('frames') == c['frames']
                      and c['videos'].get('maximum_pose_error_m', float('inf')) < 1e-6
                      for c in cases.values()),
                  scope='HDF5 timing, recorded robot motion, physical completion and supplied force peaks within configured tolerances. Rough video tracks are diagnostic.',
                  cases=cases)
    (root / 'status.json').write_text(json.dumps(status, indent=2, ensure_ascii=False) + '\n')
    fields = ['episode', 'status', 'validation_protocol', 'force_window_frames',
              'frames', 'full_reference', 'closed_and_held',
              'angle_rmse_deg', 'angle_max_error_deg', 'position_rmse_m',
              'rotation_rmse_deg', 'recorded_joint_rmse_rad', 'recorded_joint_max_error_rad',
              'pixel_rmse', 'force_peak_n']
    with (root / 'experiments.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        # The public index lists only selected final runs. Supporting caches
        # and historical candidates are not additional delivered replays.
        for path in sorted(root / folder / 'report.json' for folder in selected.values()):
            report = json.loads(path.read_text())
            if 'checks' not in report:
                continue
            validation = report.get('replay_validation', {})
            row = {key: report.get(key) for key in ('status', 'frames')}
            row.update(episode=str(path.parent.relative_to(root)), **{
                key: report['checks'].get(key) for key in ('full_reference', 'closed_and_held')})
            row.update({key: value for key, value in validation.get('metrics', {}).items() if key in fields})
            row['pixel_rmse'] = validation.get('image_validation', {}).get('pixel_rmse')
            row['force_peak_n'] = validation.get('force_validation', {}).get('simulated_peak_n')
            row['validation_protocol'] = validation.get('protocol', 'legacy_visual_validation')
            row['force_window_frames'] = validation.get('force_validation', {}).get('window_frames')
            writer.writerow(row)
    labels={'close_microwave':'微波炉','close_laptop_left':'笔记本 · 左臂',
            'close_laptop_right':'笔记本 · 右臂','peg_insertion':'插头插入'}
    configs={'close_microwave':'close_microwave/replay_config.json',
             'close_laptop_left':'close_laptop/left/replay_config.json',
             'close_laptop_right':'close_laptop/right/replay_config.json',
             'peg_insertion':'peg_insertion/replay_config.json'}
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Replay 验收</title>',
           '<style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px}article{margin:30px 0}video{width:100%}pre{white-space:pre-wrap}</style>',
           '<h1>Replay 验收与视频</h1><p>以 HDF5 帧序与 30 Hz 配置为时间基准；第三视角仅辅助初始摆放。检查机械臂跟踪、真实物理完成和用户提供的力峰值。粗略角度与图像误差保留为诊断。</p>',
           f'<p>完整视频与验收材料齐备：{status["request_complete"]}。<a href="status.json">完整状态</a> · <a href="experiments.csv">正式回放指标</a> · <a href="README.md">目录说明与历史归档</a></p>']
    if (root/'render_quality/index.html').is_file():
        parts.append('<p><a href="render_quality/index.html">高清样片与降噪对比</a>（每段 2 秒）</p>')
    for name,case in cases.items():
        folder=html.escape(case['episode'],quote=True)
        good=case['status']=='SUCCESS' and case['validation'].get('status')=='PASS'
        metrics=case['validation'].get('metrics',{})
        details={k:v for k,v in metrics.items() if k.startswith('recorded_joint')}
        if 'force_validation' in case['validation']:
            details['force_validation']=case['validation']['force_validation']
        config_link=f' · <a href="{configs[name]}">复现参数</a>' if name in configs and (root/configs[name]).is_file() else ''
        media = ''
        if case['videos'] or case.get('preview'):
            video_dir = html.escape(case.get('preview', case['episode'] + '/videos'), quote=True)
            if 'preview' in case:
                media = '<p>高清样片（2 秒），下方指标来自完整回放。</p>'
            media += (f'<video controls preload="metadata" src="{video_dir}/overview.mp4"></video>'
                      f'<p><a href="{video_dir}/source_comparison.mp4">HDF5 源画面时序对照</a></p>')
        parts.append(f'<article><h2>{labels.get(name,name)} — {"PASS" if good else "FAIL"}</h2>'
                     f'<p>{case["frames"]} 帧，物理完成：{case["checks"].get("closed_and_held")}</p>'
                     f'{media}<p><a href="{folder}/report.json">完整报告</a>{config_link}</p>'
                     f'<pre>{html.escape(json.dumps(details,indent=2,ensure_ascii=False))}</pre></article>')
    parts.append('</html>')
    (root/'index.html').write_text('\n'.join(parts))
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/replays'))
    parser.add_argument('--case', action='append', required=True, metavar='NAME=FOLDER')
    args = parser.parse_args()
    selected = dict(value.split('=', 1) for value in args.case)
    for folder in selected.values():
        if not (args.root / folder).resolve().is_relative_to(args.root.resolve()):
            parser.error('Selected episodes must be inside the replay directory')
    result = summarize(args.root, selected)
    print(json.dumps({name: case['status'] for name, case in result['cases'].items()}))
    print('request_complete:', result['request_complete'])


if __name__ == '__main__':
    main()
