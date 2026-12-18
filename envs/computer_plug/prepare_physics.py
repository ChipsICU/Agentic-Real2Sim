"""Transform the checked connector spec into the assembled computer frame.

Only rigid frame changes and the declared visual cable/far-end layout change.
The connector contact geometry, masses and clearances are retained.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from object_builder.io_utils import read,write,manifest,digest
from object_builder.geometry import build


def prepare(run,revision,assembly,output):
    import numpy as np
    from scipy.spatial.transform import Rotation
    recipe=read(assembly/'assembly.json');source=read(run/'input.json')
    original=read(run/'revisions'/revision/'object.json')
    import copy,shutil
    spec=copy.deepcopy(original);matrix=np.array(recipe['world_from_connector']);rot=matrix[:3,:3];trans=matrix[:3,3]
    for link in spec['links']:
        local=recipe['far_position_m'] if link['id']==recipe['far_link'] else link['origin_m']
        link['origin_m']=(rot@local+trans).tolist()
        for shape in link['shapes']:
            if 'surface_anchor' in shape:
                continue  # the host panel already supplies the transformed frame
            shape['center_m']=(rot@shape['center_m']).tolist()
            shape['rpy_rad']=Rotation.from_matrix(rot@Rotation.from_euler('xyz',shape['rpy_rad']).as_matrix()).as_euler('xyz').tolist()
            if 'repeat_offsets_m' in shape:
                shape['repeat_offsets_m']=(np.array(shape['repeat_offsets_m'])@rot.T).tolist()
            if shape['kind']=='cable':
                shape['path_m']=(np.array(recipe['cable_controls_m'])@rot.T).tolist()
                shape['rpy_rad']=[0,0,0]
                shape['cable']['anchor_point_m']=(rot@shape['cable']['anchor_point_m']).tolist()
                shape['cable']['floor_z_m']=-link['origin_m'][2]
    for joint in spec['joints']:joint['pivot_m']=(rot@joint['pivot_m']+trans).tolist()
    for test in spec['mating_tests']:
        for key in ('start_m','seated_m'):test[key]=(rot@test[key]+trans).tolist()
        for key in ('axis','offset_m'):test[key]=(rot@test[key]).tolist()
    for view in spec.get('views',[]):
        if view.get('visible_links')==[recipe['far_link']]:
            old=next(l['origin_m'] for l in original['links'] if l['id']==recipe['far_link'])
            view['center_m']=(np.array(view['center_m'])+np.array(recipe['far_position_m'])-old).tolist()
        view['center_m']=(rot@view['center_m']+trans).tolist();view['direction']=(rot@view['direction']).tolist()
        # The old specified regions follow the same rigid rotation.
        view['size_m']=(np.abs(rot)@view['size_m']).tolist()
        direction=np.array(view['direction']);direction/=np.linalg.norm(direction)
        center=np.array(view['center_m']);distance=np.linalg.norm(view['size_m'])*1.6
        view['camera']={'eye_m':(center+distance*direction).tolist(),'target_m':center.tolist(),
                        'up':(rot@[0,0,1]).tolist(),'focal_length_mm':24.,'horizontal_aperture_mm':24.}
    spec['views'] += [{'id':v['id'],'center_m':v['target_m'],'size_m':[.7,.8,.55],
                       'direction':(np.array(v['eye_m'])-v['target_m']).tolist(),'source':['input:task']} for v in recipe['views'][:1]]
    output.mkdir(parents=True,exist_ok=False)
    build(spec,source,output,run=run)
    write(output/'frame-transform.json',{'source_spec_sha256':digest(run/'revisions'/revision/'object.json'),
          'world_from_pair':matrix.tolist(),'rigid_rotation_determinant':float(np.linalg.det(rot)),
          'changes':'Rigid frame transformation plus declared visual cable and stationary far-end layout; mating dimensions, collision shapes, masses and friction retained.'})
    manifest(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--revision',required=True)
    p.add_argument('--assembly',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.run,a.revision,a.assembly,a.output)
