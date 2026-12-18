"""Hash-guarded object revisions; no arbitrary code execution or mutable history."""
from copy import deepcopy
import json

from .io_utils import digest


def apply_patch(parent, path, patch):
    if digest(path)!=patch['parent_sha256']:
        raise ValueError('patch parent hash mismatch')
    result=deepcopy(parent)
    def array_index(container,key):
        if key.startswith('@'):
            matches=[i for i,item in enumerate(container) if isinstance(item,dict) and item.get('id')==key[1:]]
            if len(matches)!=1:raise ValueError('patch ID not found or ambiguous: '+key)
            return matches[0]
        try:return int(key)
        except ValueError:raise ValueError('patch array selector must be an integer or @id: '+key) from None
    def member(container,key):
        if isinstance(container,list):
            index=array_index(container,key)
            if index<0 or index>=len(container):raise ValueError('patch array index out of range: '+key)
            return container[index]
        if not isinstance(container,dict) or key not in container:
            raise ValueError('patch path does not exist: '+key)
        return container[key]
    for op in patch['operations']:
        keys=[k.replace('~1','/').replace('~0','~') for k in op['path'].split('/')[1:]]
        if not op['path'].startswith('/') or not keys or keys[0] not in {'description','properties','assumptions','materials','links','joints','probes','textures','views','motions','mating_tests','detail_bindings','render_profile'}:
            raise ValueError('patch path outside editable object fields')
        target=result
        for key in keys[:-1]:
            target=member(target,key)
        key=keys[-1]
        value=json.loads(op['value_json']) if 'value_json' in op else None
        if isinstance(target,list):
            index=len(target) if key=='-' else array_index(target,key)
            limit=len(target) if op['op']=='add' else len(target)-1
            if index<0 or index>limit:raise ValueError('patch array index out of range at '+op['path'])
            if op['op']=='add':target.insert(index,value)
            elif op['op']=='remove':target.pop(index)
            else:target[index]=value
        elif isinstance(target,dict):
            if op['op']!='add':member(target,key)
            if op['op']=='remove':del target[key]
            else:target[key]=value
        else:raise ValueError('patch path parent must be an object or array')
    previous={s['id']:s for l in parent['links'] for s in l['shapes']}
    current={s['id']:s for l in result['links'] for s in l['shapes']}
    if previous.keys()-current.keys()-set(patch['allowed_removals']):
        raise ValueError('patch removed geometry without explicit allowed_removals')
    if not patch['allow_physics_change']:
        for field in ('properties','joints','probes','mating_tests'):
            if parent.get(field)!=result.get(field):
                raise ValueError('patch changed protected physics field: '+field)
        for id,s in previous.items():
            if s['collision']!='none' and s!=current.get(id):
                raise ValueError('patch changed protected collider: '+id)
        before={l['id']:{k:v for k,v in l.items() if k!='shapes'} for l in parent['links']}
        after={l['id']:{k:v for k,v in l.items() if k!='shapes'} for l in result['links']}
        if before!=after:raise ValueError('patch changed link frames or physical properties')
    return result


def compare(parent, current):
    def shapes(spec):return {s['id']:s for l in spec['links'] for s in l['shapes']}
    before,after=shapes(parent),shapes(current)
    return {'added':sorted(after.keys()-before.keys()),'removed':sorted(before.keys()-after.keys()),
            'changed':sorted(k for k in before.keys()&after.keys() if before[k]!=after[k]),
            'unchanged':sorted(k for k in before.keys()&after.keys() if before[k]==after[k]),
            'physics_fields_unchanged':all(parent.get(k)==current.get(k) for k in ('properties','joints','probes','mating_tests'))}
