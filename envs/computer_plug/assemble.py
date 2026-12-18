"""Prepare a portable computer/cord assembly using a checked connector run.

The base computer is copied, never overwritten. The inlet is located through
its rear image and the panel's actual UV mapping, including the rear-view flip.
"""
import argparse
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from object_builder.io_utils import read, write, digest


def prepare(run, validation, output):
    import numpy as np
    from object_builder.assembly import detect_dark_socket
    run=run.resolve();output=output.resolve()
    state=read(run/'state.json')
    entry=next(v for v in state['validations'] if v['id']==validation)
    root=run/'validations'/validation
    report=read(root/'report.json')
    if report['status']!='PASS':raise ValueError('assembly requires a successful paired contact validation')
    output.mkdir(parents=True,exist_ok=False)
    assets=Path(__file__).resolve().parents[2]/'assets/tasks/computer_plug'
    base=assets/'model/base'
    data=read(assets/'metadata/base_geometry.json');panel=next(p for p in data['parts'] if p['name']=='rear_panel_and_interfaces')
    detection=detect_dark_socket(base/'textures/rear.png')
    transform=np.linalg.lstsq(np.c_[np.asarray(panel['uv']),np.ones(len(panel['uv']))],np.asarray(panel['points']),rcond=None)[0]
    u,v=detection['center_uv'];center=np.array([u,1-v,1])@transform
    spec=read(run/'revisions'/entry['revision']/'object.json')
    geometry=read(run/'revisions'/entry['revision']/'geometry.json')
    test=spec['mating_tests'][0];links={l['id']:l for l in spec['links']}
    cable=next(s for l in links.values() for s in l['shapes'] if s['kind']=='cable')
    cable_link=next(l['id'] for l in links.values() if cable in l['shapes'])
    far=next(l['id'] for l in links.values() if l['id'] not in (test['socket_link'],test['moving_link']))
    # Image box determines placement; the actual checked socket geometry sets
    # the aperture size, not the photograph's uncalibrated black border.
    vertices=np.array([p for m in geometry['meshes'] if m['link']==test['moving_link'] and m['collision']=='convex' for p in m['vertices_m']])
    front=vertices[vertices[:,2]>=vertices[:,2].max()-1e-6]
    nose=front.max(0)-front.min(0)
    gap=next((p['value'] for p in spec['properties'] if 'clearance' in p['id'] and p['unit']=='m' and isinstance(p['value'],(int,float))),.0005)
    opening=[nose[0]+2*gap,nose[1]+2*gap]
    matrix=np.eye(4);matrix[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]];matrix[:3,3]=center
    far_vertices=np.array([p for m in geometry['meshes'] if m['link']==far for p in m['vertices_m']])
    ground=.0055-center[2];far_position=np.array([.36,.001-center[2]-far_vertices[:,1].min(),-.43])
    tail=far_position+np.array(cable['path_m'][-1])-np.array(links[far]['origin_m'])
    anchor=np.array(test['seated_m'])+cable['cable']['anchor_point_m']
    controls=[anchor.tolist(),[0,ground*.5,-.09],[.055,ground,-.16],[.20,ground,-.23],
              [.40,ground,-.29],[.53,ground,-.41],[.47,ground,-.56],[.25,ground,-.55],
              [.24,ground,-.41],[.35,ground,-.38],
              [float(tail[0]),ground,float(tail[2]-.03)],tail.tolist()]
    base_copy=output/'base';base_copy.mkdir();shutil.copyfile(base/'computer.usda',base_copy/'computer.usda');shutil.copytree(base/'textures',base_copy/'textures')
    connector=output/'connector';connector.mkdir()
    shutil.copyfile(root/'object.usda',connector/'object.usda')
    for folder in ('labels','textures'):
        if (root/folder).exists():shutil.copytree(root/folder,connector/folder)
    recipe={'base_asset':'base/computer.usda','connector_asset':'connector/object.usda',
            'world_from_connector':matrix.tolist(),'moving_link':test['moving_link'],'far_link':far,
            'socket_link':test['socket_link'],
            'start_m':test['start_m'],'seated_m':test['seated_m'],'far_position_m':far_position.tolist(),
            'cable_path':'Links/'+cable_link+'/'+cable['id'],'cable_radius_m':cable['radius_m'],
            'anchor_point_m':cable['cable']['anchor_point_m'],'cable_controls_m':controls,
            'panel':{'path':'Geometry/'+panel['name'],'axes':[0,2],
                     'low':[float(center[0]-opening[0]/2),float(center[2]-opening[1]/2)],
                     'high':[float(center[0]+opening[0]/2),float(center[2]+opening[1]/2)]},
            'views':[{'id':'rear_overview','eye_m':[-.68,1.45,.88],'target_m':[.18,.38,.16]},
                     {'id':'inlet_closeup','eye_m':(center+[-.12,.22,.12]).tolist(),'target_m':(center+[0,.025,0]).tolist()},
                     {'id':'rear_panel','eye_m':[0,1.12,.27],'target_m':[0,.1625,.18]},
                     {'id':'cable_and_mains','eye_m':[.52,.95,.50],'target_m':[.22,.54,.04]}],
            'motion_view':{'eye_m':(center+[-.14,.28,.11]).tolist(),'target_m':(center+[0,.05,0]).tolist()},
            'provenance':{'base_sha256':digest(base/'computer.usda'),'connector_sha256':digest(root/'object.usda'),
                          'rear_photo_sha256':digest(base/'textures/rear.png'),'detected_inlet':detection,
                          'socket_world_m':center.tolist(),'placement_method':'image connected component transformed through actual rear-panel UV, including reflected horizontal axis',
                          'assumptions':'Connector aperture clearances and floor cable route are authored approximations. Visual composition does not create new force evidence.'}}
    write(output/'assembly.json',recipe)
    shutil.copyfile(root/'report.json',output/'paired-contact-report.json')
    for f in root.glob('mating-*.json'):shutil.copyfile(f,output/f.name)
    print(output/'assembly.json')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--validation',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.run,a.validation,a.output)
