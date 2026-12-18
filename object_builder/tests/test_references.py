"""External evidence and Agent tool-loop tests; network fixtures are explicit."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import socket
import shutil
import tempfile
import unittest
from unittest import mock

from object_builder import agent, contracts as c, references as r, workflow as w
from object_builder.io_utils import read, write

EXAMPLES = Path(__file__).resolve().parents[1]/"examples"
PAGE = b'<html><script>ignored()</script><h1>FIXTURE-1 standard 2026</h1><p>Diameter: 10 mm.</p></html>'


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = read(EXAMPLES/"input.json")
        self.spec = read(EXAMPLES/"object.json")
        write(self.root/"input.json", self.source)
        self.run = self.root/"run"
        w.start(self.root/"input.json", self.run)

    def fetch(self, kind="document"):
        url = 'https://example.org/spec.html' if kind == 'document' else 'https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=test'
        with mock.patch.object(r, 'download', return_value=(PAGE, url, 'text/html', 'utf-8')):
            return r.execute(self.run, 'fetch_reference', {'url':url})

    def standard(self, record, use='normative'):
        return {'id':'size_rule','designation':'FIXTURE-1','edition':'2026', 'title':'Fixture dimensions',
                'clause':'1', 'source':record['id'], 'quote':'Diameter: 10 mm.', 'use':use,
                'applicability':'confirmed','applicability_reason':'Synthetic 10 mm fixture only'}

    def test_html_catalog_links_and_hidden_scripts(self):
        page=r.Page('https://openstd.samr.gov.cn/bzgk/gb/std_list')
        page.feed('<script>not normative</script><a onclick="showInfo(\'0123456789ABCDEF0123456789ABCDEF\')">GB/T fixture</a>')
        self.assertNotIn('not normative',''.join(page.text))
        self.assertIn('newGbInfo?hcno=',page.links[0]['url'])

    def test_public_url_rejects_local_address_and_credentials(self):
        for addr in ('127.0.0.1','10.0.0.1','169.254.169.254','::1'):
            with mock.patch.object(socket,'getaddrinfo',return_value=[(0,0,0,'',(addr,80))]):
                with self.assertRaisesRegex(ValueError,'non-public'):
                    r.public_url('http://example.org/')
        with self.assertRaisesRegex(ValueError,'credentials'):
            r.public_url('https://user:secret@example.org')

    def test_redirect_is_checked_before_following(self):
        with mock.patch.object(r,'public_url',side_effect=ValueError('non-public')):
            with self.assertRaisesRegex(ValueError,'non-public'):
                r.PublicRedirect().redirect_request(None,None,302,'',{},'http://127.0.0.1/')

    def test_failed_fetch_consumes_budget_and_is_preserved(self):
        write(self.run/'runtime.local.json', {'external':{'max_calls':1}})
        with mock.patch.object(r,'download',side_effect=TimeoutError):
            result=r.execute(self.run,'fetch_reference',{'url':'https://example.org/'})
        self.assertEqual(result['status'],'ERROR')
        self.assertEqual(result['error'],'TimeoutError')
        with self.assertRaisesRegex(ValueError,'budget exhausted'):
            self.fetch()
        self.assertEqual(len(r.evidence(self.run)),1)

    def test_catalog_cannot_back_dimensions_and_invented_quote_rejected(self):
        record=self.fetch('catalog')
        spec={'standards':[self.standard(record)]}
        with self.assertRaisesRegex(ValueError,'catalog/search'):
            r.validate_standards(spec,[record])
        spec['standards'][0]['use']='metadata'
        r.validate_standards(spec,[record])
        spec['standards'][0]['quote']='Invented tolerance: 20 micrometres'
        with self.assertRaisesRegex(ValueError,'does not occur'):
            r.validate_standards(spec,[record])

    def test_standard_property_requires_normative_confirmed_source(self):
        record=self.fetch()
        self.spec['standards']=[self.standard(record)]
        self.spec['properties'].append({'id':'diameter','value':.01,'unit':'m',
            'origin':'standard_reference','evidence':['standard:size_rule']})
        c.validate_spec(self.spec,self.source)
        r.validate_standards(self.spec,[record])
        self.spec['standards'][0]['applicability']='assumed'
        with self.assertRaisesRegex(ValueError,'confirmed applicability'):
            c.validate_spec(self.spec,self.source)

    def test_reference_survives_next_request_and_tampering_rejected(self):
        record=self.fetch()
        state=w.revise(self.run,'use fetched evidence')
        request=read(self.run/state['pending']['path'])
        self.assertIn(record['id'],[e['id'] for e in request['evidence']])
        (self.run/'references/e0001/source.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            r.evidence(self.run)

    def test_workflow_rejects_ungrounded_standard_before_build(self):
        self.spec['standards']=[self.standard({'id':'external:missing'})]
        state=w.status(self.run); request=read(self.run/state['pending']['path'])
        reply={'request_id':request['request_id'],'request_sha256':request['request_sha256'],
               'producer':{'kind':'fixture','name':'test'},'result':self.spec}
        write(self.root/'reply.json',reply)
        with self.assertRaisesRegex(ValueError,'retrieved text'):
            w.submit(self.run,self.root/'reply.json')
        self.assertFalse(any((self.run/'revisions').iterdir()))

    def test_agent_calls_reference_tool_then_returns_spec(self):
        request=read(self.run/w.status(self.run)['pending']['path'])
        messages=[{'role':'assistant','content':None,'tool_calls':[{'id':'tool1','type':'function',
            'function':{'name':'fetch_reference','arguments':json.dumps({'url':'https://example.org/spec.html'})}}]},
            {'role':'assistant','content':json.dumps(self.spec)}]
        payloads=[]
        def respond(req,timeout):
            payloads.append(json.loads(req.data))
            return io.BytesIO(json.dumps({'choices':[{'message':messages.pop(0)}]}).encode())
        with mock.patch.dict(os.environ,{'FIXTURE_KEY':'not-a-real-key'}), \
             mock.patch.object(agent.urllib.request,'urlopen',side_effect=respond), \
             mock.patch.object(r,'download',return_value=(PAGE,'https://example.org/spec.html','text/html','utf-8')):
            reply=agent.ask(self.run,request,{'key_env':'FIXTURE_KEY','model':'fixture','base_url':'https://fixture.invalid'})
        self.assertEqual(reply['result'],self.spec)
        tool=payloads[1]['messages'][-1]
        self.assertEqual(tool['role'],'tool')
        self.assertEqual(json.loads(tool['content'])['id'],'external:e0001')
        self.assertEqual(len(r.evidence(self.run)),1)

    def test_unsupported_or_scanned_document_never_claims_text_success(self):
        text,links,status=r.text_content(b'opaque','application/octet-stream',None,'https://example.org/',r.DEFAULTS)
        self.assertEqual(status,'UNSUPPORTED_CONTENT');self.assertEqual(text,'')

    def test_invented_standard_number_and_edition_rejected(self):
        record=self.fetch(); spec={'standards':[self.standard(record)]}
        spec['standards'][0]['designation']='FABRICATED-2'
        with self.assertRaisesRegex(ValueError,'designation'):
            r.validate_standards(spec,[record])
        spec['standards'][0]['designation']='FIXTURE-1'
        spec['standards'][0]['edition']='2088'
        with self.assertRaisesRegex(ValueError,'edition'):
            r.validate_standards(spec,[record])

    def test_disabled_access_makes_no_request(self):
        write(self.run/'runtime.local.json',{'external':{'enabled':False}})
        with mock.patch.object(r,'download') as download:
            with self.assertRaisesRegex(ValueError,'disabled'):
                self.fetch()
            download.assert_not_called()

    def test_unknown_tool_is_recorded_as_failure(self):
        result=r.execute(self.run,'unregistered_tool',{})
        self.assertEqual(result['status'],'ERROR')
        self.assertEqual(len(r.evidence(self.run)),1)

    def test_standard_reference_cannot_prove_functional_pass(self):
        record=self.fetch()
        state=w.status(self.run);request=read(self.run/state['pending']['path'])
        review={'decision':'accept','checks':[{'requirement':'open_lid','status':'PASS',
                'evidence':[record['id']],'reason':'fixture claim'}],'reason':'fixture','instructions':[]}
        with self.assertRaisesRegex(ValueError,'successful simulator probe'):
            w._validate_review(self.run,state,request,review)

    @unittest.skipUnless(shutil.which('pdftotext'), 'optional native PDF text extractor unavailable')
    def test_actual_pdf_text_extraction(self):
        # A synthetic one-page PDF, not a national standard or network result.
        stream=b'BT /F1 12 Tf 20 200 Td (FIXTURE-1 2026 Diameter 10 mm) Tj ET'
        objects=[b'<< /Type /Catalog /Pages 2 0 R >>',
                 b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                 b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
                 b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
                 b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream']
        data=b'%PDF-1.4\n';offsets=[0]
        for n,obj in enumerate(objects,1):
            offsets.append(len(data));data+=str(n).encode()+b' 0 obj\n'+obj+b'\nendobj\n'
        xref=len(data)
        data+=b'xref\n0 6\n0000000000 65535 f \n'
        for offset in offsets[1:]:data+=f'{offset:010d} 00000 n \n'.encode()
        data+=f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
        text,links,status=r.text_content(data,'application/pdf',None,'https://example.org/fixture.pdf',r.DEFAULTS)
        self.assertEqual(status,'TEXT_EXTRACTED')
        self.assertIn('FIXTURE-1 2026 Diameter 10 mm',text)


if __name__=='__main__':unittest.main()
