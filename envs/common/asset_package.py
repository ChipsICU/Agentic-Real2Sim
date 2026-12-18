"""Publish an object's runtime files using the repository asset contract.

This adapter has no simulator dependency. Builder evidence stays in the run;
only the reachable USD payload and named object specification enter assets/.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

BUILTIN_MATERIALS = {'OmniGlass.mdl'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def name_for(path):
    path = Path(path)
    parts = [re.sub(r'[^a-z0-9_]', '_', part.lower()) for part in path.parts[:-1]]
    parts.append(re.sub(r'[^a-z0-9_]', '_', path.stem.lower()) + path.suffix.lower())
    return Path(*parts)


def copy_payload(entry, output):
    """Copy the local USD dependency closure, normalizing only file paths."""
    entry, output = Path(entry).resolve(), Path(output)
    root = entry.parent
    pending, names, contents = [entry], {entry: Path('scene.usda')}, {}
    while pending:
        source = pending.pop()
        if source in contents:
            continue
        if source.suffix.lower() not in ('.usda', '.usd'):
            contents[source] = None
            continue
        text = source.read_text()
        references = []
        for raw in re.findall(r'@([^@]+)@', text):
            if raw in BUILTIN_MATERIALS:
                continue
            target = (source.parent / raw).resolve()
            if Path(raw).is_absolute() or not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f'USD dependency must be an existing local file: {raw}')
            relative = name_for(target.relative_to(root))
            if relative in names.values() and names.get(target) != relative:
                raise ValueError(f'Normalized asset filename collision: {relative}')
            names[target] = relative
            references.append((raw, target))
            pending.append(target)
        contents[source] = (text, references)
    import os
    for source, relative in names.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = contents[source]
        if content is None:
            shutil.copyfile(source, destination)
        else:
            text, references = content
            for raw, target in references:
                replacement = Path(os.path.relpath(output / names[target], destination.parent)).as_posix()
                text = text.replace('@' + raw + '@', '@' + replacement + '@')
            destination.write_text(text)
    return {str(relative): {'source_file': str(source.relative_to(root)),
                            'source_sha256': digest(source)} for source, relative in names.items()}


def seal(asset, metadata):
    """Record local payload hashes after metadata/README have been written."""
    asset = Path(asset)
    manifest = asset / 'metadata/provenance.json'
    metadata = dict(metadata, schema_version=1, entrypoint='model/scene.usda')
    metadata['files_sha256'] = {str(p.relative_to(asset)): digest(p)
        for p in sorted(asset.rglob('*')) if p.is_file() and p != manifest}
    write(manifest, metadata)
    return metadata


def install_builder_asset(bundle, asset, asset_id, source_label):
    """Install a checked Object Builder delivery without overwriting assets."""
    from object_builder.io_utils import verify
    bundle, asset = Path(bundle).resolve(), Path(asset).resolve()
    if asset.exists():
        raise ValueError(f'Asset already exists: {asset}; publish a new asset ID')
    if not re.fullmatch(r'[a-z][a-z0-9_]*', asset_id):
        raise ValueError('asset_id must be a lower-case snake_case identifier')
    verify(bundle)
    report = json.loads((bundle / 'package-validation.json').read_text())
    if report.get('status') != 'PASS' or not report.get('checks', {}).get('independently_reopened_asset_bytes'):
        raise ValueError('Builder package must have passed independent USD reopen checks')
    asset.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='asset_install_', dir=asset.parent) as folder:
        prepared = Path(folder) / asset_id
        (prepared / 'metadata').mkdir(parents=True)
        mapping = copy_payload(bundle / 'object.usda', prepared / 'model')
        for source, target in [('object.json', 'object_spec.json'), ('package-validation.json', 'builder_validation.json')]:
            if (bundle / source).is_file():
                shutil.copyfile(bundle / source, prepared / 'metadata' / target)
        (prepared / 'README.md').write_text(
            f'# {asset_id}\n\n## 用途\n\nObject Builder 生成的任务物体。\n\n'
            '## 文件\n\n`model/scene.usda` 是运行入口；`metadata/` 保存规格、来源和校验。\n\n'
            '## 使用\n\n由任务配置的 `task` 字段引用此目录，场景层负责布局、机器人和相机。\n\n'
            '## 参数与限制\n\n原始验证范围见 `metadata/builder_validation.json`；发布资产不等于完成机器人任务验收。\n')
        seal(prepared, {'asset_id': asset_id, 'source': source_label,
             'source_manifest_sha256': digest(bundle / 'manifest.json'), 'source_files': mapping,
             'builder_revision': report.get('revision'), 'scope': report.get('scope'),
             'robot_task_validated': False})
        prepared.rename(asset)
    return asset
