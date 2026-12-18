"""Geometry/repair diagnostics use synthetic fixtures, not simulator evidence."""
import tempfile
import unittest
from pathlib import Path
from copy import deepcopy

from object_builder.geometry import mesh
from object_builder.geometry_tools import audit_mesh, sample_route
from object_builder.io_utils import read, write, digest
from object_builder.revisions import apply_patch
from object_builder import contracts as c


class DiagnosticsTests(unittest.TestCase):
    def test_panel_cut_removes_area_and_preserves_uv(self):
        from object_builder.assembly import cut_rectangle
        vertices=[[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]]
        uv=[[0,0],[1,0],[1,1],[0,1]]
        points,faces,tex=cut_rectangle(vertices,[[0,1,2],[0,2,3]],uv,[0,2],[-.5,-.5],[.5,.5])
        area=0.
        for face in faces:
            a,b,c=[points[i] for i in face]
            area+=abs((b[0]-a[0])*(c[2]-a[2])-(b[2]-a[2])*(c[0]-a[0]))/2
            center=[sum(points[i][k] for i in face)/3 for k in (0,2)]
            self.assertFalse(all(abs(v)<.5 for v in center))
        self.assertAlmostEqual(area,3.)
        for p,t in zip(points,tex):
            self.assertAlmostEqual(t[0],(p[0]+1)/2)
            self.assertAlmostEqual(t[1],(p[2]+1)/2)

    def test_open_tray_and_rounded_solid_have_shared_outward_edges(self):
        for kind in ('tray','rounded_box','extrusion'):
            shape=dict(id=kind,kind=kind,size_m=[.1,.15,.05],wall_m=.002,corner_radius_m=.004,
                       polygon_m=[[-.05,-.04],[.05,-.04],[.04,.04],[-.04,.04]],height_m=.04,
                       rpy_rad=[0,0,0],center_m=[0,0,0])
            vertices,faces=mesh(shape);record=dict(id=kind,vertices_m=vertices,triangles=faces)
            result,normals=audit_mesh(record)
            self.assertEqual(result['boundary_edges'],0)
            self.assertEqual(result['nonmanifold_edges'],0)
            self.assertEqual(result['winding_conflicts'],0)
            self.assertGreater(result['signed_volume_m3'],0)
            self.assertEqual(len(normals),len(vertices))

    def test_curve_passes_through_controls_without_zero_tangents(self):
        controls=[[0,0,0],[0,.03,0],[.05,.08,.01],[.1,.08,0]]
        points=sample_route(controls,8)
        for i,point in enumerate(controls):self.assertEqual(points[i*8],point)
        with self.assertRaisesRegex(ValueError,'duplicate'):sample_route([[0,0,0],[0,0,0]])

    def test_patch_parent_and_collider_protection(self):
        spec=read(Path(__file__).parents[1]/'examples/object.json')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'object.json';write(path,spec)
            patch=dict(parent_sha256=digest(path),reason='test',operations=[dict(op='replace',path='/description',value_json='"updated"')],allowed_removals=[],allow_physics_change=False)
            updated=apply_patch(spec,path,patch)
            self.assertEqual(updated['description'],'updated');self.assertNotEqual(spec['description'],'updated')
            patch['operations']=[dict(op='remove',path='/links/0/shapes/0')]
            with self.assertRaisesRegex(ValueError,'removed geometry'):apply_patch(spec,path,patch)
            patch['parent_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'parent hash'):apply_patch(spec,path,patch)

    def test_patch_uses_stable_ids_and_rejects_invalid_indices(self):
        spec=read(Path(__file__).parents[1]/'examples/object.json')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'object.json';write(path,spec)
            patch=dict(parent_sha256=digest(path),reason='test',operations=[
                dict(op='replace',path='/materials/@silver/roughness',value_json='0.7')],
                allowed_removals=[],allow_physics_change=False)
            out=apply_patch(spec,path,patch)
            self.assertEqual(out['materials'][0]['roughness'],.7)
            patch['operations'][0]['path']='/materials/99/roughness'
            with self.assertRaisesRegex(ValueError,'out of range'):apply_patch(spec,path,patch)

    def test_explicit_role_cannot_silently_hide_visual_collision(self):
        root=Path(__file__).parents[1]/'examples';spec=read(root/'object.json');source=read(root/'input.json')
        spec['links'][0]['shapes'][0]['role']='visual'
        with self.assertRaisesRegex(ValueError,'visual-only'):c.validate_spec(spec,source)

    def test_camera_fit_recovers_synthetic_perspective(self):
        import cv2
        import numpy as np
        from PIL import Image
        from object_builder.diagnostics import fit_camera
        points=np.array([[x,y,z] for x in (-.1,.1) for y in (-.12,.12) for z in (-.05,.05)],dtype=float)
        projected,_=cv2.projectPoints(points,np.array([.2,-.3,.1]),np.array([.01,.02,1.]),np.array([[800.,0,400],[0,800.,300],[0,0,1]]),None)
        args={'landmarks':[{'point_m':p.tolist(),'uv':(q/[799,599]).tolist()} for p,q in zip(points,projected[:,0])],'max_rms_px':1.}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);Image.new('RGB',(800,600),'white').save(folder/'source.png')
            result=fit_camera(folder/'source.png',args,folder)
            self.assertLess(result['camera']['rms_px'],1e-4)

    def test_motion_metric_detects_abrupt_full_surface_switch(self):
        from PIL import Image
        from object_builder.motion import temporal_metrics,encode_video
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);files=[]
            for i,v in enumerate((20,22,180,21)):
                name=f'{i}.png';Image.new('RGB',(64,64),(v,v,v)).save(folder/name);files.append(name)
            result=temporal_metrics([folder/f for f in files],[[0,0,64,64]]*4)
            self.assertEqual(result['quality'],'SUSPECT_FLICKER')
            self.assertTrue(encode_video(folder,files,'test.mp4',8)['decoded_complete'])
