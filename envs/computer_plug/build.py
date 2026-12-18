"""Reproduce the photo Agent run and publish its checked computer assembly.

All generated shapes come from the Agent candidate. This case adapter only
places its declared mating interface onto the existing computer's rear image.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from object_builder.io_utils import read, write, digest
from object_builder.delivery import export, verify_archive
from object_builder.runtime import environment
from object_builder import workflow
from .assemble import prepare as prepare_assembly
from .prepare_physics import prepare as prepare_physics


def seal(output):
    """Retain public pipeline source and hash all payloads, including inventories."""
    output=Path(output)
    for source, relative in [(PROJECT/'object_builder','object_builder'),
                             (Path(__file__).parent,'computer/plug')]:
        target=output/'pipeline_source'/relative;target.mkdir(parents=True,exist_ok=True)
        for path in source.glob('*.py'):shutil.copyfile(path,target/path.name)
    files={str(p.relative_to(output)):digest(p) for p in sorted(output.rglob('*'))
           if p.is_file() and p != output/'manifest.json'}
    write(output/'manifest.json',{'schema_version':'1.0','files':files})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as target:
        for path in sorted(output.rglob('*')):
            if path.is_file():target.write(path,path.relative_to(output))
    verify_archive(output,archive)


def publish(run, output):
    run, output = run.resolve(), output.resolve()
    state = workflow.status(run)
    if not state.get('accepted'):
        raise ValueError('publication requires final Agent/Critic acceptance')
    exported = export(run)
    if output.exists():
        raise ValueError('output already exists; use a new directory')
    output.mkdir(parents=True)
    shutil.copytree(exported['path'], output/'pair')
    revision = state['accepted']
    entries = [v for v in state['validations'] if v['revision'] == revision]
    accepted = next(v for v in reversed(entries)
                    if read(run/v['path']/'report.json').get('mode') == 'independent_reopen'
                    and read(run/v['path']/'report.json').get('status') == 'PASS')
    config = read(run/'runtime.local.json')
    launcher = Path(config['launcher'])

    def worker(script, args, log, *, usd_only=False):
        env = environment()
        if usd_only:
            # USD-only adapter uses the configured Isaac distribution's own
            # libraries without launching an unnecessary Kit instance.
            libs = sorted((launcher.parent/'extscache').glob('omni.usd.libs-*'))
            if len(libs) != 1:
                raise ValueError('expected one configured Isaac USD library bundle')
            env['PYTHONPATH'] = str(libs[0])
            env['LD_LIBRARY_PATH'] = str(libs[0]/'bin') + os.pathsep + env.get('LD_LIBRARY_PATH','')
        with log.open('w') as handle:
            subprocess.run([str(launcher), str(PROJECT/'object_builder'/script), *map(str,args)],
                           env=env, stdout=handle, stderr=subprocess.STDOUT,
                           check=True, timeout=900)

    assembly = output/'assembly'
    prepare_assembly(run, accepted['id'], assembly)
    recipe = read(assembly/'assembly.json')
    trajectory = next(p.name for p in assembly.glob('mating-*-aligned.json'))
    recipe['trajectory_file'] = trajectory
    write(assembly/'assembly.json', recipe)
    worker('assembly_worker.py', ['--recipe',assembly/'assembly.json','--output',assembly],
           output/'compose.log', usd_only=True)
    source = output/'physics-source'
    prepare_physics(run, revision, assembly, source)
    background = assembly/'computer-plug-ready.usda'
    for folder, reopen in [('physics', None), ('physics-reopen', output/'physics/object.usda')]:
        args = ['--bundle',source,'--output',output/folder,'--background',background]
        if reopen:
            args += ['--reopen',reopen]
        worker('isaac_worker.py', args, output/(folder+'.log'))
        report = read(output/folder/'report.json')
        if report['status'] != 'PASS':
            raise ValueError(folder+' failed; retained report and artifacts in output')
    worker('assembly_viewer.py', ['--stage',assembly/'computer-plug-inserted.usda',
           '--recipe',assembly/'assembly.json','--trajectory',assembly/trajectory,
           '--headless','--output',output/'previews'], output/'preview.log')
    preview = read(output/'previews/report.json')
    video = preview.get('replay',{})
    if not video.get('decoded_complete') or not video.get('frames'):
        raise ValueError('missing complete video evidence')
    write(output/'publication.json', {
        'status':'PASS', 'source_run':run.name, 'revision':revision,
        'source_validation':accepted['id'],
        'computer_sha256':recipe['provenance']['base_sha256'],
        'standalone_pair':'pair/object.usda',
        'standalone_cord':'assembly/power-cord.usda',
        'computer_scene':'assembly/computer-plug-inserted.usda',
        'physical_scene':'physics-reopen/studio.usda',
        'video':'previews/computer-insertion.mp4',
        'scope':'Agent/Critic accepted appearance; actual assumed-geometry PhysX contact fixture and independent reopen. Video replays recorded local fixture positions. Cable is visual endpoint following, not elastic dynamics. No electrical, robot or real-product validation.'})
    seal(output)
    print(output/'publication.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--input',type=Path,default=PROJECT/'data/real/computer_plug/input.json')
    parser.add_argument('--max-revisions',type=int,default=8)
    parser.add_argument('--publish-only',action='store_true')
    args = parser.parse_args()
    if not (args.run/'state.json').exists():
        if args.publish_only or args.runtime is None:
            parser.error('a new run requires --runtime')
        workflow.start(args.input,args.run,max_revisions=args.max_revisions,runtime=args.runtime)
    if not args.publish_only:
        workflow.auto(args.run)
    publish(args.run,args.output)


if __name__ == '__main__':
    main()
