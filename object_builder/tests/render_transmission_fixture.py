"""Create a synthetic regression bundle; never presented as a real object."""
import argparse
from pathlib import Path
from object_builder.geometry import build
from object_builder.geometry_tools import tray
from object_builder.io_utils import write,manifest


def prepare(root):
    from PIL import Image
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    Image.new('RGB',(64,64),(25,25,25)).save(root/'inputs/roughness.png')
    properties=[{'id':key,'value':None,'unit':unit,'origin':'unknown','evidence':['input:description']}
                for key,unit in [('mass','kg'),('friction','dimensionless')]]
    source={'schema_version':'1.1','description':'Synthetic transparent moving tray regression; not a user object or reality evidence.',
            'images':[{'id':'roughness','path':'inputs/roughness.png','description':'synthetic constant roughness map'}],
            'properties':properties,'task':'kinematic render regression only',
            'requirements':[{'id':'temporal','kind':'motion_visual','description':'Record a complete transparent tray cycle','required':True}]}
    base={'id':'base','origin_m':[0,0,0],'mass_property':'mass','friction_property':'friction','shapes':[
        {'id':'plinth','kind':'box','center_m':[0,0,-.01],'rpy_rad':[0,0,0],'size_m':[.32,.24,.01],
         'material':'blue','collision':'none','role':'visual','source':['input:description']} ]}
    v,f=tray([.10,.15,.03],.001,.004)
    drawer={'id':'drawer','origin_m':[0,0,.015],'mass_property':'mass','friction_property':'friction','shapes':[
        {'id':'visible_tray','kind':'mesh','center_m':[0,0,0],'rpy_rad':[0,0,0],'vertices_m':v,'triangles':f,
         'uv':[[(p[0]+.05)/.1,(p[1]+.075)/.15] for p in v],
         'material':'clear','collision':'none','role':'visual','source':['input:description']},
        {'id':'collision_auxiliary','kind':'box','center_m':[0,0,0],'rpy_rad':[0,0,0],'size_m':[.1,.15,.03],
         'material':'blue','collision':'convex','role':'collision','source':['input:description']} ]}
    spec={'schema_version':'1.1','object_id':'transparent_tray_fixture','description':source['description'],
          'frame':'right_handed_X_right_Y_back_Z_up_metres','base':'base','fixed_base':True,'properties':properties,
          'assumptions':[],'links':[base,drawer],
          'materials':[{'id':'blue','color_srgb':[.2,.42,.55],'roughness':.4,'metallic':0,'opacity':1,'source':['input:description']},
                       {'id':'clear','color_srgb':[1,1,1],'roughness':.08,'metallic':0,'opacity':1,'source':['input:description'],
                        'maps':{'roughness':'roughness'},'dielectric':{'ior':1.49,'transmission_color':[.98,.99,1.],
                        'attenuation_distance_m':1.,'thin_walled':False}}],
          'joints':[{'id':'slide','kind':'prismatic','parent':'base','child':'drawer','pivot_m':[0,0,.015],'axis':'X','limits':[0,.08],'source':['input:description']}],
          'probes':[],'textures':[{'id':'roughness','image':'roughness','corners_uv':[[0,0],[1,0],[1,1],[0,1]],'size_px':[64,64],
                                 'neutralize_green':False,'fill_regions':[],'edge_fill_px':0,'source':['input:description'],'reason':'synthetic mapped dielectric regression'}],
          'views':[{'id':'moving','center_m':[.04,0,.015],'size_m':[.23,.18,.06],'direction':[1,-1,1],'source':['input:description']}],
          'motions':[{'id':'cycle','view':'moving','joint':'slide','range':[0,.08],'duration_s':4,'fps':16,
                      'tracked_shape':'visible_tray','requirement':'temporal'}],'render_profile':'transmissive'}
    bundle=root/'bundle';bundle.mkdir();build(spec,source,bundle,run=root);manifest(bundle);write(root/'input.json',source)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.output)
