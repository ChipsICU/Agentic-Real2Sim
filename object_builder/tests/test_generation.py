"""Mock orchestration checks are distinct from real model/simulator evidence."""
from copy import deepcopy
from pathlib import Path
from unittest import mock
import tempfile
import unittest

from object_builder import contracts as c, workflow as w
from object_builder.geometry import build
from object_builder.io_utils import read, write, manifest
from object_builder.runtime import configuration

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = read(EXAMPLES / "input.json")
        self.spec = read(EXAMPLES / "object.json")
        write(self.root / "input.json", self.source)
        self.run = self.root / "run"

    def test_generated_mesh_compiles_actual_vertices_and_colors(self):
        self.source["images"] = [{"id":"object","path":"inputs/object.png","description":"fixture"}]
        shape = self.spec["links"][0]["shapes"][0]
        shape.update(kind="generated_mesh", generation={"backend":"sam3d","image":"object","seed":10})
        with self.assertRaisesRegex(ValueError,"completed model"):
            build(self.spec,self.source,self.root)
        generated = {shape["id"]:{"vertices_m":[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
                      "triangles":[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],"colors_srgb":[[.2,.3,.4]]*4}}
        build(self.spec,self.source,self.root,generated)
        self.assertEqual(read(self.root/"geometry.json")["meshes"][0]["colors_srgb"],[[.2,.3,.4]]*4)

    def test_unknown_generator_image_rejected(self):
        shape=self.spec["links"][0]["shapes"][0]
        shape.update(kind="generated_mesh",generation={"backend":"sam3d","image":"absent","seed":4})
        with self.assertRaisesRegex(ValueError,"unknown input image"):
            c.validate_spec(self.spec,self.source)

    def test_different_model_environment_and_pth_rejected(self):
        env=self.root/"env"; (env/"runtime").mkdir(parents=True)
        launcher=env/"runtime/python.sh";launcher.write_text("#!/bin/sh\n");launcher.chmod(0o755)
        cfg=read(EXAMPLES/"runtime.example.json")
        cfg.update(launcher=str(launcher),model_site=str(self.root/"another-env/site"))
        config=self.root/"config.json";write(config,cfg)
        with self.assertRaisesRegex(ValueError,"inside"):
            configuration(config)
        site=env/"model-site";site.mkdir();(site/"foreign.pth").write_text("/old/venv")
        cfg["model_site"]=str(site);write(config,cfg)
        with self.assertRaisesRegex(ValueError,".pth"):
            configuration(config)

    def test_invalid_runtime_leaves_no_partial_run(self):
        config=self.root/'invalid-runtime.json';write(config,{})
        with self.assertRaises(ValueError):
            w.start(self.root/'input.json',self.run,runtime=config)
        self.assertFalse(self.run.exists())

    def test_runtime_snapshot_is_immutable(self):
        env=self.root/'env';(env/'runtime').mkdir(parents=True)
        launcher=env/'runtime/python.sh';launcher.write_text('#!/bin/sh\n');launcher.chmod(0o755)
        config=read(EXAMPLES/'runtime.example.json')
        config.update(launcher=str(launcher),model_site=str(env/'model-site'))
        path=self.root/'runtime.json';write(path,config)
        w.start(self.root/'input.json',self.run,runtime=path)
        frozen=read(self.run/'runtime.local.json');frozen['agent']['model']='changed'
        write(self.run/'runtime.local.json',frozen)
        with self.assertRaisesRegex(ValueError,'immutable input changed: runtime'):
            w.status(self.run)

    def test_automatic_critic_retries_twice_then_accepts(self):
        w.start(self.root/"input.json",self.run,max_revisions=3)
        write(self.run/"runtime.local.json",{"agent":{"max_invalid_replies":2}})
        calls=[]
        def ask(run,request,config,correction=None):
            calls.append(request["role"])
            state=w.status(run)
            if request["role"]=="construct":
                result=deepcopy(self.spec);result["description"]=f"mock revision {state['revisions']+1}"
            else:
                accepted=state["revisions"]==3
                result={"decision":"accept" if accepted else "revise",
                        "checks":[{"requirement":"open_lid","status":"PASS" if accepted else "FAIL",
                                   "evidence":[state['validations'][-1]['id']],"reason":"scripted mock review"}],
                        "reason":"mock","instructions":[] if accepted else ["regenerate with corrected geometry"]}
            return {"request_id":request["request_id"],"request_sha256":request["request_sha256"],
                    "producer":{"kind":"fixture","name":"mock Agent"},"result":result}
        def simulate(run):
            state=w.status(run);number=len(state["validations"])+1;vid=f"v{number:04d}"
            folder=run/"validations"/vid;folder.mkdir()
            write(folder/"report.json",{"status":"PASS","images":[],"probes":[{"requirement":"open_lid","passed":True}]})
            manifest(folder);state["validations"].append({"id":vid,"revision":state["current"],"path":str(folder.relative_to(run))})
            return w._issue(run,state,"review")
        with mock.patch('object_builder.agent.ask',side_effect=ask),mock.patch.object(w,'simulate',side_effect=simulate):
            state=w.auto(self.run)
        self.assertEqual(state["status"],"ACCEPTED_FIXTURE")
        self.assertEqual(state["revisions"],3)
        self.assertEqual(calls,['construct','review']*3)
        self.assertEqual(len(list((self.run/'revisions').iterdir())),3)

    def test_critic_unknown_never_becomes_accepted_at_budget(self):
        w.start(self.root/'input.json',self.run,max_revisions=1)
        request=read(self.run/w.status(self.run)['pending']['path'])
        reply={"request_id":request['request_id'],"request_sha256":request['request_sha256'],
               "producer":{"kind":"fixture","name":"test"},"result":self.spec}
        write(self.root/'reply.json',reply);state=w.submit(self.run,self.root/'reply.json')
        request=read(self.run/state['pending']['path'])
        reply.update(request_id=request['request_id'],request_sha256=request['request_sha256'],result={
            "decision":"revise","checks":[{"requirement":"open_lid","status":"UNKNOWN","evidence":["candidate:static-report.json"],"reason":"unverified"}],
            "reason":"unknown must not pass","instructions":["retry"]})
        write(self.root/'reply.json',reply);state=w.submit(self.run,self.root/'reply.json')
        self.assertEqual(state['status'],'BUDGET_EXHAUSTED');self.assertIsNone(state['accepted'])


if __name__=='__main__':unittest.main()
