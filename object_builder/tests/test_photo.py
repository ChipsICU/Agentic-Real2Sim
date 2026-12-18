"""Synthetic offline contracts and image tests; no simulator/model success claims."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from object_builder import contracts as c, workflow as w
from object_builder.geometry import build, mesh
from object_builder.photo import panel, prepare_input, textures
from object_builder.io_utils import read, write, digest, verify

EXAMPLES=Path(__file__).resolve().parents[1]/'examples'

class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        from PIL import Image
        Image.new('RGB',(100,80),(80,160,70)).save(self.root/'sample.png')
        prepare_input(self.root,'synthetic fixture',self.root/'input.json',[190,370,325],['width','height','depth'],True)
        self.source=read(self.root/'input.json')
        self.spec=read(EXAMPLES/'object.json')
        self.spec['properties']=deepcopy(self.source['properties'])
        self.spec['links']=[self.spec['links'][0]];self.spec['joints']=[];self.spec['probes']=[]
        self.spec['links'][0].update(mass_property='mass',friction_property='friction')
        self.spec['links'][0]['shapes']=self.spec['links'][0]['shapes'][:1]
        self.shape=self.spec['links'][0]['shapes'][0]
        self.shape.update(kind='panel',size_m=[.19,.325,.001],collision='none',source=['image:photo_01'],
                          panel={'corner_radius_m':0,'resolution':[20,20],'holes':[]})
        self.texture={'id':'surface','image':'photo_01','corners_uv':[[0,0],[1,0],[1,1],[0,1]],
                      'size_px':[100,80],'neutralize_green':True,'fill_regions':[],
                      'edge_fill_px':0,'source':['image:photo_01'],'reason':'synthetic test'}
        self.spec['textures']=[self.texture]
        self.spec['materials']=[self.spec['materials'][0]]
        self.spec['materials'][0].update(texture='surface',source=['input:description'])
        self.shape['material']=self.spec['materials'][0]['id']
        self.ground={'status':'ready','image_observations':[{'image':'photo_01','visible_faces':['face'],
                      'observations':'synthetic','uncertainties':'unknown'}],
                     'parts':[{'id':'shell','description':'shell','attachment':'base','evidence_images':['photo_01'],'geometry_plan':'panel'}],
                     'dimensions_xyz_m':[.19,.325,.37],'dimension_reason':'explicit', 'questions':[],
                     'construction_plan':'panel','appearance_plan':'photo','uncertainties':['synthetic']}

    def reply(self,run,result):
        state=w.status(run);request=read(run/state['pending']['path']);path=self.root/'response.json'
        write(path,{'request_id':request['request_id'],'request_sha256':request['request_sha256'],
                    'producer':{'kind':'fixture','name':'unit test'},'result':result});return path

    def test_explicit_axis_order_and_neutral_inventory(self):
        self.assertEqual(self.source['dimensions']['xyz_m'],[.19,.325,.37])
        self.assertEqual(self.source['images'][0]['id'],'photo_01')
        with self.assertRaisesRegex(ValueError,'explicit'):
            prepare_input(self.root,'fixture',self.root/'bad.json',[190,370,325])

    def test_input_tolerance_is_a_constraint_not_a_fabricated_measurement(self):
        prop={'id':'tolerance_alias','value':.0005,'unit':'m','origin':'user_requirement','evidence':['input:dimensions']}
        self.spec['properties'].append(prop);c.validate_spec(self.spec,self.source)
        prop['value']=.005
        with self.assertRaisesRegex(ValueError,'must come from input'):c.validate_spec(self.spec,self.source)
        prop.update(value=.0005,origin='user_measurement')
        with self.assertRaisesRegex(ValueError,'must come from input'):c.validate_spec(self.spec,self.source)

    def test_grounding_complete_coverage_and_immutable_dimensions(self):
        c.validate_grounding(self.ground,self.source)
        self.ground['image_observations'][0]['image']='missing'
        with self.assertRaisesRegex(ValueError,'every input'):c.validate_grounding(self.ground,self.source)
        self.ground['image_observations'][0]['image']='photo_01';self.ground['dimensions_xyz_m']=[.19,.37,.325]
        with self.assertRaisesRegex(ValueError,'dimensions'):c.validate_grounding(self.ground,self.source)

    def test_grounding_saved_and_frozen_before_construction(self):
        run=self.root/'run';state=w.start(self.root/'input.json',run)
        self.assertEqual(read(run/state['pending']['path'])['role'],'ground')
        state=w.submit(run,self.reply(run,self.ground));self.assertEqual(state['revisions'],0)
        self.assertEqual(read(run/state['pending']['path'])['context']['grounding'],self.ground)
        (run/'grounding.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'immutable'):w.status(run)

    def test_invalid_reply_budget_survives_auto_restart(self):
        from unittest.mock import patch
        run=self.root/'run';w.start(self.root/'input.json',run)
        write(run/'runtime.local.json',{'agent':{'max_invalid_replies':3}})
        with patch('object_builder.agent.ask',side_effect=ValueError('synthetic invalid reply')) as ask:
            state=w.auto(run)
            self.assertEqual(state['status'],'AGENT_FAILED');self.assertEqual(ask.call_count,3)
            self.assertEqual(w.auto(run)['status'],'AGENT_FAILED');self.assertEqual(ask.call_count,3)

    def test_unresolved_grounding_waits_without_fabricating_geometry(self):
        run=self.root/'run';w.start(self.root/'input.json',run)
        self.ground.update(status='needs_input',questions=['Which dimension is the height?'])
        state=w.submit(run,self.reply(run,self.ground))
        self.assertEqual(state['status'],'WAITING_FOR_INPUT');self.assertIsNone(state['pending'])
        self.assertEqual(state['revisions'],0)

    def test_corner_validation_and_removal_requires_policy(self):
        c.validate_spec(self.spec,self.source)
        self.texture['corners_uv']=[[0,0],[1,1],[1,0],[0,1]]
        with self.assertRaisesRegex(ValueError,'convex'):c.validate_spec(self.spec,self.source)
        self.texture['corners_uv']=[[0,0],[1,0],[1,1],[0,1]]
        self.source['appearance']['remove_green_spill']=False
        with self.assertRaisesRegex(ValueError,'explicit'):c.validate_spec(self.spec,self.source)

    def test_rectification_preserves_original_and_removes_green(self):
        import numpy as np
        from PIL import Image
        original=digest(self.root/'sample.png');out=self.root/'out';out.mkdir()
        records=textures(self.spec,self.source,out,self.root)
        pix=np.asarray(Image.open(out/'textures/surface.png'))
        self.assertTrue(np.all(pix[:,:,0]==pix[:,:,1]));self.assertTrue(np.all(pix[:,:,1]==pix[:,:,2]))
        self.assertEqual(records['surface']['green_pixels_neutralized'],8000)
        self.assertEqual(digest(self.root/'sample.png'),original)

    def test_green_correction_preserves_colored_marks_and_blends(self):
        import numpy as np
        from PIL import Image
        pixels=np.zeros((80,100,3),dtype='uint8')
        pixels[:]=[80,80,70];pixels[:,:,1]=np.linspace(60,150,100).astype('uint8')
        pixels[:10,:10]=[20,40,180];pixels[:10,90:]=[200,50,20]
        Image.fromarray(pixels).save(self.root/'sample.png')
        out=self.root/'out';out.mkdir();textures(self.spec,self.source,out,self.root)
        result=np.asarray(Image.open(out/'textures/surface.png'))
        self.assertEqual(result[5,5].tolist(),[20,40,180])
        self.assertEqual(result[5,95].tolist(),[200,50,20])
        self.assertLess(abs(np.diff(result[40].astype(float),axis=0)).max(),5)

    def test_local_surface_fill_recovers_background_gradient(self):
        import numpy as np
        from PIL import Image
        yy,xx=np.mgrid[:80,:100]
        expected=np.repeat((120+.2*xx+.1*yy)[:,:,None],3,axis=2).astype('uint8')
        damaged=expected.copy();damaged[25:55,35:65]=10
        Image.fromarray(damaged).save(self.root/'sample.png')
        self.texture.update(neutralize_green=False,fill_regions=[{'min_uv':[.30,.25],'max_uv':[.70,.75],'method':'local_surface'}])
        out=self.root/'out';out.mkdir();textures(self.spec,self.source,out,self.root)
        actual=np.asarray(Image.open(out/'textures/surface.png'))
        self.assertLess(np.abs(actual[25:55,35:65].astype(float)-expected[25:55,35:65]).mean(),3)
        self.assertTrue(np.array_equal(actual[:10],expected[:10]))

    def test_surface_fill_does_not_import_dark_boundary_into_edge(self):
        import numpy as np
        from PIL import Image
        pixels=np.full((80,100,3),140,dtype='uint8');pixels[60:,:15]=5
        Image.fromarray(pixels).save(self.root/'sample.png')
        self.texture.update(neutralize_green=False,fill_regions=[{'min_uv':[.02,.65],'max_uv':[.25,1.],'method':'local_surface'}])
        out=self.root/'out';out.mkdir();textures(self.spec,self.source,out,self.root)
        result=np.asarray(Image.open(out/'textures/surface.png'))
        self.assertGreater(result[-1,0].min(),130)
        self.assertTrue(np.array_equal(result[:20],pixels[:20]))

    def test_perspective_corner_order_and_inpaint_records(self):
        import numpy as np
        from PIL import Image
        pixels=np.zeros((80,100,3),dtype='uint8');pixels[:40,:50]=[200,0,0];pixels[:40,50:]=[0,0,200]
        pixels[40:,:50]=[200,200,0];pixels[40:,50:]=[200,0,200]
        Image.fromarray(pixels).save(self.root/'sample.png')
        self.texture.update(neutralize_green=False,corners_uv=[[1,0],[1,1],[0,1],[0,0]],fill_regions=[{'min_uv':[.45,.45],'max_uv':[.55,.55]}])
        out=self.root/'out';out.mkdir();records=textures(self.spec,self.source,out,self.root)
        p=np.asarray(Image.open(out/'textures/surface.png'))
        self.assertEqual(p[10,10].tolist(),[0,0,200]);self.assertGreater(records['surface']['filled_pixels'],0)

    def test_holes_are_real_and_uv_tracks_vertices(self):
        self.shape['panel']['holes']=[{'kind':'ellipse','center_uv':[.5,.5],'size_uv':[.5,.5]}]
        vertices,faces,uv=panel(self.shape)
        self.assertEqual(len(vertices),len(uv))
        for f in faces:
            centroid=[sum(uv[i][k] for i in f)/3 for k in range(2)]
            self.assertGreater(sum(((v-.5)/.25)**2 for v in centroid),.7)
        self.assertLess(len(faces),800)
        self.shape['collision']='convex'
        with self.assertRaisesRegex(ValueError,'visual surface'):c.validate_spec(self.spec,self.source)

    def test_texture_artifacts_and_dimensions_checked_by_compiler(self):
        out=self.root/'out';out.mkdir();report=build(self.spec,self.source,out,run=self.root)
        self.assertFalse(report['dimensions_check']['passed']);self.assertEqual(report['status'],'FAIL')
        geometry=read(out/'geometry.json')['meshes'][0]
        self.assertEqual(len(geometry['uv']),len(geometry['vertices_m']))
        self.assertFalse(geometry['texture_alpha']);self.assertIn('map_Kd textures/surface.png',(out/'object.mtl').read_text())

    def test_reviewer_cannot_accept_dimension_failure_or_missing_render(self):
        run=self.root/'run';w.start(self.root/'input.json',run)
        w.submit(run,self.reply(run,self.ground))
        state=w.submit(run,self.reply(run,self.spec))
        candidate=run/'revisions'/state['current']
        report=read(candidate/'static-report.json')
        # Add explicitly synthetic evidence only to test the gate, never claim a render.
        fake=run/'fake.png';fake.write_bytes(b'offline evidence fixture')
        request=read(run/state['pending']['path'])
        request['evidence'] += [{'id':'render','path':'fake.png','kind':'simulator_image','sha256':digest(fake)}]
        review={'decision':'accept','checks':[{'requirement':r['id'],'status':'PASS',
                 'evidence':['image:photo_01','render','candidate:static-report.json'],'reason':'fixture'} for r in self.source['requirements']],
                 'reason':'fixture','instructions':[]}
        with self.assertRaisesRegex(ValueError,'numeric dimensions'):
            w._validate_review(run,state,request,review)
        report['status']='PASS';report['dimensions_check']['passed']=True;write(candidate/'static-report.json',report)
        with self.assertRaisesRegex(ValueError,'successful current simulator'):
            w._validate_review(run,state,request,review)

    def test_photo_acceptance_is_provisional_until_review_of_reopened_asset(self):
        run=self.root/'run';w.start(self.root/'input.json',run)
        w.submit(run,self.reply(run,self.ground))
        self.shape.pop('panel')
        self.shape.update(kind='box',size_m=[.19,.325,.37],center_m=[0,0,.185],rpy_rad=[0,0,0])
        self.spec['materials'][0].pop('texture')
        w.submit(run,self.reply(run,self.spec))

        def evidence(mode, status='PARTIAL'):
            state=w.status(run);n=len(state['validations'])+1;vid=f'v{n:04d}'
            out=run/'validations'/vid;out.mkdir()
            (out/'view.png').write_bytes(b'explicit offline fixture, not a render')
            write(out/'report.json',{'mode':mode,'status':status,'images':['view.png']})
            from object_builder.io_utils import manifest
            manifest(out)
            state['validations'].append({'id':vid,'revision':state['current'],'path':f'validations/{vid}'})
            return w._issue(run,state,'review'),vid

        def review(vid):
            return {'decision':'accept','checks':[{'requirement':r['id'],'status':'PASS',
                    'evidence':['image:photo_01',vid+':view.png','candidate:static-report.json'],
                    'reason':'explicit offline fixture'} for r in self.source['requirements']],
                    'reason':'offline fixture','instructions':[]}

        _,first=evidence('build')
        state=w.submit(run,self.reply(run,review(first)))
        self.assertEqual(state['status'],'AWAITING_REOPEN')
        self.assertIsNone(state['accepted']);self.assertIsNone(state['pending'])
        _,failed=evidence('independent_reopen','FAIL')
        with self.assertRaisesRegex(ValueError,'latest simulator validation failed'):
            w.submit(run,self.reply(run,review(failed)))
        _,final=evidence('independent_reopen')
        state=w.submit(run,self.reply(run,review(final)))
        self.assertEqual(state['status'],'ACCEPTED_FIXTURE')
        self.assertEqual(state['accepted'],'r0001')

    def test_surface_anchor_follows_panel_rotation_and_uv(self):
        import math
        self.shape.update(center_m=[0,-.2,.3],rpy_rad=[math.pi/2,0,0])
        self.spec['links'][0]['origin_m']=[0,0,0]
        feature={'id':'button','kind':'cylinder','radius_m':.01,'height_m':.02,
                 'center_m':[0,0,0],'rpy_rad':[0,0,0],'material':self.shape['material'],
                 'collision':'none','source':['image:photo_01'],
                 'surface_anchor':{'panel':self.shape['id'],'uv':[.75,.25],'normal_offset_m':.005}}
        # Feature uses an untextured material; its host keeps the photo texture.
        material=deepcopy(self.spec['materials'][0]);material.pop('texture');material['id']='metal'
        self.spec['materials'].append(material);feature['material']='metal'
        self.spec['links'][0]['shapes'].append(feature)
        out=self.root/'out';out.mkdir();build(self.spec,self.source,out,run=self.root)
        vertices=read(out/'geometry.json')['meshes'][1]['vertices_m']
        centre=[sum(v[i] for v in vertices)/len(vertices) for i in range(3)]
        for actual,expected in zip(centre,[.0475,-.205,.21875]):self.assertAlmostEqual(actual,expected)
        feature['center_m']=[1,0,0]
        with self.assertRaisesRegex(ValueError,'center_m must be zero'):c.validate_spec(self.spec,self.source)

    def test_export_rejects_unaccepted_or_unreopened_asset(self):
        from object_builder.delivery import export
        run=self.root/'run';w.start(self.root/'input.json',run)
        with self.assertRaisesRegex(ValueError,'accepted'):export(run)

    def test_image_tools_crop_coordinates_and_texture_match_compiler(self):
        from object_builder.image_tools import execute
        from PIL import Image
        run=self.root/'run';state=w.start(self.root/'input.json',run)
        request=read(run/state['pending']['path'])
        source=run/request['source_input']['images'][0]['path'];original=source.read_bytes()
        result=execute(run,request,'inspect_image',{'evidence_id':'image:photo_01',
                       'min_uv':[.25,.25],'max_uv':[.75,.75]})
        self.assertEqual(result['status'],'PREVIEW')
        self.assertEqual(result['crop_box_xyxy_px'],[24,19,76,61])
        self.assertEqual(result['source_size_px'],[100,80])
        self.assertEqual(source.read_bytes(),original)
        result=execute(run,request,'preview_texture',{'texture':self.texture})
        self.assertEqual(result['status'],'PREVIEW')
        out=self.root/'texture-compile';out.mkdir()
        textures(self.spec,request['source_input'],out,run)
        self.assertEqual(digest(run/result['images'][0]),digest(out/'textures/surface.png'))
        with Image.open(run/result['images'][0]) as preview:
            self.assertEqual(preview.size,(100,80))
        verify(run/'image_tools/t0002')

    def test_image_tools_reject_unknown_sources_bad_corners_and_unapproved_green(self):
        from object_builder.image_tools import execute
        run=self.root/'run';state=w.start(self.root/'input.json',run)
        request=read(run/state['pending']['path'])
        result=execute(run,request,'inspect_image',{'evidence_id':'../../secret.png',
                       'min_uv':[0,0],'max_uv':[1,1]})
        self.assertEqual(result['status'],'ERROR')
        bad=deepcopy(self.texture);bad['corners_uv'][1]=bad['corners_uv'][0]
        result=execute(run,request,'preview_texture',{'texture':bad})
        self.assertIn('convex',result['error'])
        request['source_input']['appearance']['remove_green_spill']=False
        result=execute(run,request,'preview_texture',{'texture':self.texture})
        self.assertIn('explicit input',result['error'])
        source=run/request['source_input']['images'][0]['path'];source.write_bytes(b'changed')
        result=execute(run,request,'inspect_image',{'evidence_id':'image:photo_01',
                       'min_uv':[0,0],'max_uv':[1,1]})
        self.assertIn('source changed',result['error'])

    def test_agent_receives_image_tool_preview_as_image_and_records_timing(self):
        import io,json,os
        from unittest.mock import patch
        from object_builder import agent
        run=self.root/'run';state=w.start(self.root/'input.json',run)
        request=read(run/state['pending']['path'])
        messages=[{'role':'assistant','content':None,'tool_calls':[{'id':'zoom_1','type':'function',
                   'function':{'name':'inspect_image','arguments':json.dumps({'evidence_id':'image:photo_01',
                               'min_uv':[.2,.2],'max_uv':[.8,.8]})}}]},
                  {'role':'assistant','content':json.dumps(self.ground)}]
        payloads=[]
        def respond(req,timeout):
            payloads.append(json.loads(req.data))
            return io.BytesIO(json.dumps({'choices':[{'message':messages.pop(0)}]}).encode())
        with patch.dict(os.environ,{'FIXTURE_KEY':'not-a-real-key'}), \
             patch.object(agent.urllib.request,'urlopen',side_effect=respond):
            result=agent.ask(run,request,{'key_env':'FIXTURE_KEY','model':'fixture','base_url':'https://fixture.invalid'})
        self.assertEqual(result['result'],self.ground)
        self.assertEqual(payloads[1]['messages'][-2]['role'],'tool')
        self.assertEqual(payloads[1]['messages'][-1]['content'][-1]['type'],'image_url')
        record=read(run/'agent_calls/call-0002.json')
        self.assertEqual(record['image_calls_so_far'],1)
        self.assertGreaterEqual(record['elapsed_s'],0)

    def test_auto_reviews_first_render_without_reopening_a_rejected_candidate(self):
        from unittest.mock import patch
        from object_builder.io_utils import manifest
        run=self.root/'run';w.start(self.root/'input.json',run)
        w.submit(run,self.reply(run,self.ground));state=w.submit(run,self.reply(run,self.spec))
        out=run/'validations/v0001';out.mkdir()
        write(out/'report.json',{'status':'PARTIAL','mode':'build','images':[]});manifest(out)
        state['validations'].append({'id':'v0001','revision':state['current'],'path':'validations/v0001'})
        state=w._issue(run,state,'review')
        write(run/'runtime.local.json',{'agent':{}})
        request=read(run/state['pending']['path'])
        result={'decision':'stop','checks':[{'requirement':r['id'],'status':'UNKNOWN','evidence':['candidate:static-report.json'],
                 'reason':'offline fixture'} for r in self.source['requirements']],
                 'reason':'offline fixture','instructions':[]}
        reply={'request_id':request['request_id'],'request_sha256':request['request_sha256'],
               'producer':{'kind':'fixture','name':'test'},'result':result}
        with patch('object_builder.agent.ask',return_value=reply),patch.object(w,'simulate') as simulate:
            self.assertEqual(w.auto(run)['status'],'STOPPED')
            simulate.assert_not_called()

    def test_annulus_is_closed_outward_and_has_open_centre(self):
        vertices,faces=mesh({'id':'ring','kind':'annulus','radius_m':.1,'inner_radius_m':.07,
                              'height_m':.02,'center_m':[0,0,0],'rpy_rad':[0,0,0]})
        edges={};volume=0
        for face in faces:
            a,b,d=[vertices[i] for i in face]
            volume+=a[0]*(b[1]*d[2]-b[2]*d[1])+a[1]*(b[2]*d[0]-b[0]*d[2])+a[2]*(b[0]*d[1]-b[1]*d[0])
            for a,b in zip(face,face[1:]+face[:1]):edges[a,b]=edges.get((a,b),0)+1
        self.assertGreater(volume,0)
        self.assertTrue(all(n==1 and edges.get((b,a))==1 for (a,b),n in edges.items()))
        self.assertGreater(min((v[0]**2+v[1]**2)**.5 for v in vertices),.069)

if __name__=='__main__':unittest.main()
