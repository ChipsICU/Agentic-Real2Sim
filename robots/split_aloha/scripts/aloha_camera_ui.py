"""Live RGB/depth panels and viewport-only frusta for the three Dabai rigs."""
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom
from aloha_cameras import NAMES, COLORS, CameraStreams, apply_camera, camera_path, frustum_local
from aloha_model import HERE, CONFIG
from paths import ASSETS, CONFIGS


def save_settings(settings,path=None):
    """Persist just sensor settings; never serialize live joint/PhysX state."""
    path=Path(path or CONFIGS/'aloha_config.json')
    config=json.loads(path.read_text());config['cameras']=copy.deepcopy(settings)
    temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(config,indent=2)+'\n');temp.replace(path)
    if path.resolve()==(CONFIGS/'aloha_config.json').resolve():
        asset=Usd.Stage.Open(str(ASSETS/'SplitAloha.usdc'))
        for name in NAMES:apply_camera(asset,name,settings[name])
        asset.GetRootLayer().Save();CONFIG['cameras']=copy.deepcopy(settings)
        manifest_path=CONFIGS/'manifest.json'
        if manifest_path.exists():
            m=json.loads(manifest_path.read_text())
            for r in m['files']:
                if r['path'] in ('configs/aloha_config.json','assets/SplitAloha.usdc'):
                    r['sha256']=hashlib.sha256((HERE/r['path']).read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(m,indent=2)+'\n')


class CameraUI:
    def __init__(self,stage,streams=None):
        import omni.ui as ui
        import omni.ui.scene as sc
        from omni.kit.viewport.utility import get_active_viewport_window
        self.ui=ui;self.sc=sc;self.stage=stage
        self.settings=copy.deepcopy(CONFIG['cameras']);self.original=copy.deepcopy(self.settings)
        self.streams=streams or CameraStreams(stage,self.settings)
        self.controls={};self.providers={};self.windows=[];self.selected=NAMES[0];self.dirty=True;self.last_matrices=None
        with Usd.EditContext(stage,stage.GetSessionLayer()):
            for name in NAMES:apply_camera(stage,name,self.settings[name])
        self.viewport_window=get_active_viewport_window();self.scene_view=None
        if self.viewport_window:
            with self.viewport_window.get_frame('Dabai camera frusta'):
                self.scene_view=sc.SceneView()
            self.viewport_window.viewport_api.add_scene_view(self.scene_view)
        controls=ui.Window('Dabai DC1 | Camera controls',width=430,height=840)
        self.windows.append(controls)
        with controls.frame:
            with ui.VStack(spacing=5):
                ui.Label('640 x 480 RGB | 640 x 400 depth | 30 fps',height=24)
                selector=ui.ComboBox(0,*NAMES,height=26)
                selector.model.add_item_changed_fn(self.select)
                self.status=ui.Label('Extrinsics: USD axes X right, Y up, Z backward.',height=34,word_wrap=True)
                with ui.ScrollingFrame():
                    self.form=ui.Frame();self.form.set_build_fn(self.build_form)
                with ui.HStack(height=30):
                    ui.Button('Save settings',clicked_fn=self.save)
                    ui.Button('Reset selected',clicked_fn=self.reset)
                with ui.HStack(height=30):
                    ui.Button('Save RGB + depth',clicked_fn=self.snapshot)
                    ui.Button('Overview',clicked_fn=self.overview)
        feeds=ui.Window('Dabai DC1 | Live RGB and depth',width=672,height=810)
        self.windows.append(feeds)
        with feeds.frame:
            with ui.ScrollingFrame():
                with ui.VStack(spacing=5):
                    for name in NAMES:
                        ui.Label(name+'   RGB / depth (metres)',height=22)
                        with ui.HStack(height=180,spacing=4):
                            for stream in ('color','depth'):
                                provider=ui.ByteImageProvider();self.providers[name,stream]=provider
                                s=self.settings[name][stream]
                                provider.set_bytes_data([0]*(s['width']*s['height']*4),[s['width'],s['height']])
                                ui.ImageWithProvider(provider,width=ui.Fraction(1),height=180,fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        self.controls_window=controls;self.feeds_window=feeds;self.layout_ticks=0
        self.last_uploaded_sequence=0;self.joint_window=None
        self.refresh_frusta()

    def select(self,model,_):
        self.selected=NAMES[model.get_item_value_model().as_int];self.form.rebuild()

    def build_form(self):
        ui=self.ui;name=self.selected;s=self.settings[name]
        with ui.VStack(spacing=4):
            ui.Label('Orbbec Dabai DC1 | '+s['mount'],height=26)
            ui.Label('Optical pose offset from CAD mount',height=25)
            for key,title,scale in [('offset_m','Translation (mm)',1000),('rpy_deg','Rotation XYZ (deg)',1),
                                    ('depth_offset_m','Depth relative to RGB (mm)',1000),('depth_rpy_deg','Depth rotation XYZ (deg)',1)]:
                with ui.CollapsableFrame(title,collapsed=key.startswith('depth_')):
                    with ui.VStack():
                        for i,axis in enumerate(('X','Y','Z')):
                            with ui.HStack(height=24):
                                ui.Label(axis,width=82)
                                field=ui.FloatDrag(min=-1000 if scale==1000 else -180,max=1000 if scale==1000 else 180,step=.1)
                                field.model.set_value(float(s[key][i]*scale))
                                field.model.add_value_changed_fn(lambda m,n=name,k=key,j=i,z=scale:self.change(n,k,j,m.as_float/z))
                                self.controls[name,key,i]=field.model
            for stream in ('color','depth'):
                v=s[stream]
                with ui.CollapsableFrame(f'{stream}: {v["width"]} x {v["height"]} intrinsics',collapsed=False):
                    with ui.VStack():
                        for i,key in enumerate(('fx','fy','cx','cy')):
                            with ui.HStack(height=24):
                                ui.Label(key,width=82);field=ui.FloatDrag(min=1 if i<2 else -1000,max=4000,step=.1)
                                field.model.set_value(v['intrinsics'][i]);field.model.add_value_changed_fn(lambda m,n=name,k=stream,j=i:self.change(n,k,j,m.as_float))
                                self.controls[name,stream,i]=field.model
            for key,title in [('show_color_frustum','Show RGB frustum'),('show_depth_frustum','Show depth frustum')]:
                with ui.HStack(height=24):
                    box=ui.CheckBox(width=24);box.model.set_value(s[key]);ui.Label(title)
                    box.model.add_value_changed_fn(lambda m,n=name,k=key:self.change(n,k,None,m.as_bool))
                    self.controls[name,key,None]=box.model
            for key,label,low,high in [('frustum_length_m','Frustum display length (m)',.05,3),('near_m','Near clip (m)',.005,1),('far_m','Far clip (m)',1,30)]:
                with ui.HStack(height=24):
                    ui.Label(label,width=235);field=ui.FloatDrag(min=low,max=high,step=.01);field.model.set_value(s[key])
                    field.model.add_value_changed_fn(lambda m,n=name,k=key:self.change(n,k,None,m.as_float))
                    self.controls[name,key,None]=field.model
            ui.Button('Look through selected RGB camera',height=26,clicked_fn=self.look_through)
            ui.Label('Depth-to-RGB extrinsics and lens distortion were not supplied. Default depth pose equals RGB; distortion = 0.',word_wrap=True,height=62)

    def change(self,name,key,index,value):
        settings=copy.deepcopy(self.settings[name])
        if key in ('color','depth'):settings[key]['intrinsics'][index]=float(value)
        elif index is not None:settings[key][index]=float(value)
        else:settings[key]=value
        try:
            with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):apply_camera(self.stage,name,settings)
        except (AssertionError,ValueError) as exc:
            self.status.text='Invalid setting: '+str(exc);return
        self.settings[name]=settings;self.streams.settings=copy.deepcopy(self.settings);self.dirty=True
        self.status.text='Preview updated. Save settings to keep changes.'
        self.refresh_frusta()

    def save(self):
        save_settings(self.settings);self.status.text='Saved to configs/aloha_config.json and assets/SplitAloha.usdc.'

    def reset(self):
        name=self.selected;self.settings[name]=copy.deepcopy(self.original[name])
        with Usd.EditContext(self.stage,self.stage.GetSessionLayer()):apply_camera(self.stage,name,self.settings[name])
        self.streams.settings=copy.deepcopy(self.settings);self.dirty=True;self.form.rebuild();self.refresh_frusta()
        self.status.text='Restored settings from this launch. Save to persist.'

    def snapshot(self):
        if not self.streams.latest:self.status.text='Waiting for camera images.';return
        dest=HERE/'output/captures'/time.strftime('%Y%m%d_%H%M%S')
        self.streams.save_snapshot(dest);self.status.text='Saved output/captures/'+dest.name

    def look_through(self):
        if self.viewport_window:self.viewport_window.viewport_api.camera_path=camera_path(self.stage,self.selected)

    def overview(self):
        if self.viewport_window:self.viewport_window.viewport_api.camera_path='/World/Cameras/ThreeQuarter'

    def refresh_frusta(self):
        if not self.scene_view:return
        cache=UsdGeom.XformCache();matrices={}
        for name in NAMES:
            for stream in ('color','depth'):
                matrices[name,stream]=cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(camera_path(self.stage,name,stream)))
        values=np.array([np.array(m) for m in matrices.values()])
        if not self.dirty and self.last_matrices is not None and np.array_equal(values,self.last_matrices):return
        self.last_matrices=values;self.dirty=False;self.scene_view.scene.clear()
        with self.scene_view.scene:
            for (name,stream),tr in matrices.items():
                s=self.settings[name]
                if not s['show_'+stream+'_frustum']:continue
                pts=frustum_local(s[stream],s['frustum_length_m'])
                points=[list(tr.Transform(Gf.Vec3d(*p))) for p in pts]
                color=COLORS[name] if stream=='color' else tuple(.55+.45*x for x in COLORS[name][:3])+(1.,)
                for i,j in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
                    self.sc.Line(points[i],points[j],color=color,thickness=2 if stream=='color' else 1)

    def update(self,simulation_time):
        self.layout_ticks+=1
        if self.layout_ticks==5 and self.viewport_window:
            viewport=self.ui.Workspace.get_window(self.viewport_window.name)
            if viewport:
                self.controls_window.dock_in(viewport,self.ui.DockPosition.LEFT,.25)
                self.feeds_window.dock_in(viewport,self.ui.DockPosition.RIGHT,.38)
        if self.layout_ticks==7 and self.joint_window:
            controls=self.ui.Workspace.get_window(self.controls_window.title)
            if controls:self.joint_window.dock_in(controls,self.ui.DockPosition.SAME)
        self.refresh_frusta()
        # Render products are inactive during plain app.update(); explicitly render
        # without advancing physics. UI overlays remain outside the sensor products.
        if simulation_time-self.streams.last_time>=1/30-1e-8:
            from envs.common.rendering import capture_state, LIVE_SUBFRAMES
            capture_state(subframes=LIVE_SUBFRAMES, reset=False, pause_timeline=False)
            self.streams.sample(simulation_time)
        # Capture callers may have sampled already; still upload their new frame.
        if self.streams.sequence==self.last_uploaded_sequence:return
        for key,arr in self.streams.latest.items():
            if key[1]=='color':rgba=np.ascontiguousarray(arr,dtype=np.uint8)
            else:
                valid=np.isfinite(arr)&(arr>0);t=np.clip(arr/5.,0,1);t=np.nan_to_num(t,nan=1,posinf=1)
                rgb=np.stack([np.clip(1.5-abs(4*t-3),0,1),np.clip(1.5-abs(4*t-2),0,1),np.clip(1.5-abs(4*t-1),0,1)],axis=-1)
                rgb[~valid]=0;rgba=np.concatenate([(rgb*255).astype(np.uint8),np.full((*arr.shape,1),255,np.uint8)],axis=-1)
            self.providers[key].set_data_array(rgba.ravel(),[rgba.shape[1],rgba.shape[0]])
        self.last_uploaded_sequence=self.streams.sequence

    def close(self):
        if self.viewport_window and self.scene_view:self.viewport_window.viewport_api.remove_scene_view(self.scene_view)
        if self.scene_view:self.scene_view.scene.clear()
        for window in self.windows:window.destroy()
        self.streams.close()
