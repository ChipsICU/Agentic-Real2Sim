"""Export only accepted, independently reopened assets; never include credentials."""
from pathlib import Path
import re
import shutil
import zipfile

from .io_utils import read, write, verify, manifest, digest, inside


def verify_archive(output, archive):
    import hashlib
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC failure')
        expected = read(output/'manifest.json')['files']
        if set(z.namelist()) != set(expected) | {'manifest.json'}:
            raise ValueError('ZIP inventory mismatch')
        for name, sha in {**expected, 'manifest.json':digest(output/'manifest.json')}.items():
            if hashlib.sha256(z.read(name)).hexdigest() != sha:
                raise ValueError('ZIP hash mismatch')


def export(run):
    from .workflow import status
    run = Path(run).resolve()
    state = status(run)
    revision = state.get('accepted')
    if not revision:
        raise ValueError('export requires an accepted revision')
    candidate = run/'revisions'/revision
    verify(candidate)
    validations = [inside(run,v['path']) for v in state['validations'] if v['revision']==revision]
    successful = [p for p in validations if read(p/'report.json').get('mode')=='independent_reopen'
                  and read(p/'report.json').get('status') in ('PASS','PARTIAL')]
    if not successful:
        raise ValueError('export requires independent USD reopen')
    validated = successful[-1]; verify(validated)
    destination = run/('delivery-'+revision)
    if destination.exists():
        verify(destination)
        verify_archive(destination, destination.with_suffix('.zip'))
        return {'status':'EXPORTED','path':str(destination),'archive':str(destination.with_suffix('.zip'))}
    output=run/('delivery-'+revision+'.incomplete')
    if output.exists():
        failed=run/(output.name+f'-failed-{len(list(run.glob(output.name+"-failed-*")))+1}')
        output.rename(failed)
    output.mkdir()
    for name in ('object.json','geometry.json','object.obj','object.mtl','static-report.json','texture-report.json','mesh-audit.json','revision.json','changes.json','patch.json'):
        if (candidate/name).exists():shutil.copyfile(candidate/name,output/name)
    for name in ('textures','labels'):
        if (candidate/name).exists():shutil.copytree(candidate/name,output/name)
    shutil.copyfile(validated/'object.usda',output/'object.usda')
    if (validated/'threequarter.png').is_file():
        shutil.copyfile(validated/'threequarter.png',output/'preview.png')
    shutil.copyfile(run/'input.json',output/'input.json')
    shutil.copytree(run/'inputs',output/'inputs')
    if (run/'grounding.json').exists():shutil.copyfile(run/'grounding.json',output/'grounding.json')
    evidence=output/'evidence';evidence.mkdir()
    for root in validations:
        evidence_destination=evidence/root.name;evidence_destination.mkdir()
        for path in [*root.glob('*.json'), *root.glob('*.png'), *root.glob('*.mp4')]:
            if path.exists():
                # The bundle manifest reserves manifest.json; retain the
                # validation inventory as ordinary, hash-covered evidence.
                name='source-manifest.json' if path.name=='manifest.json' else path.name
                shutil.copyfile(path,evidence_destination/name)
    for path in (run/'reviews').glob('*.json'):
        review=read(path)
        if review['revision']==revision:shutil.copyfile(path,evidence/path.name)
    # Only the reproducible public worker/package source, not local runtime config or API records.
    shutil.copytree(validated/'worker_source',output/'worker_source')
    from .usd_materials import asset_dependencies
    files=['object.usda', *asset_dependencies(read(candidate/'geometry.json'))]
    same_bytes=all(digest(output/name)==digest(validated/name) for name in files)
    asset_refs=re.findall(r'@([^@]+)@',(output/'object.usda').read_text())
    refs_ok=all(name=='OmniGlass.mdl' or inside(output,name).is_file() for name in asset_refs)
    report={'status':'PASS' if same_bytes and refs_ok else 'FAIL', 'revision':revision,
            'acceptance_status':state['status'],'producers':state['producers'],
            'checks':{'independently_reopened_asset_bytes':same_bytes,'relative_asset_references_resolve':refs_ok},
            'source_validation':validated.name,'physics':read(validated/'report.json').get('physics_status'),
            'scope':'Byte-identical copy of independently reopened USD/textures; package hashes and ZIP integrity, no new physics or final evaluation.'}
    if report['status']!='PASS':raise ValueError('delivery validation failed')
    # Open the exported file in a fresh process, then render/test its identical
    # contents. A directory hash check alone cannot validate a delivered USD.
    if (run/'runtime.local.json').is_file():
        import subprocess
        from .runtime import environment
        config=read(run/'runtime.local.json');check=output/'evidence'/'package_reopen'
        worker=output/'worker_source'/'object_builder'/'isaac_worker.py'
        with (output/'package-reopen.log').open('w') as log:
            proc=subprocess.run([config['launcher'],str(worker.resolve()),'--bundle',str(candidate.resolve()),
                '--reopen',str((output/'object.usda').resolve()),'--output',str(check.resolve())],
                env=environment(),stdout=log,stderr=subprocess.STDOUT,timeout=900)
        reopened=read(check/'report.json') if (check/'report.json').exists() else {}
        if proc.returncode or reopened.get('status') not in ('PASS','PARTIAL'):
            raise ValueError('exported asset failed fresh package-path reopen; see package-reopen.log')
        report['checks']['package_path_reopen']=True
        report['scope']+=' Fresh package-path USD open and identical-copy render/probe also passed.'
    write(output/'package-validation.json',report)
    (output/'README.md').write_text('# Generated object asset\n\nOpen `object.usda` in Isaac Sim. Units: metres, Z up. OBJ/MTL and relative textures are included.\n\nRead `grounding.json`, `object.json`, `texture-report.json` and `evidence/` for decisions, assumptions and actual simulator/Critic records. Unknown physical properties do not constitute physical validation. `package-validation.json` records byte identity and any actual package-path reopening.\n')
    manifest(output);verify(output)
    output.rename(destination);output=destination
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(output))
    verify_archive(output, archive)
    return {'status':'EXPORTED','path':str(output),'archive':str(archive)}
