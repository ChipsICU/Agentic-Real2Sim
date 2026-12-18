"""Bounded, resumable file-Agent workflow. All paths in records are run-relative."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import os
import time

from . import contracts as c
from .geometry import build
from .io_utils import digest, inside, manifest, read, verify, write


@contextmanager
def locked(run):
    with (Path(run) / ".writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _save(run, state):
    write(run / "state.json", state)
    return state


def _state(run):
    state = read(run / "state.json")
    for name, expected in state["input_hashes"].items():
        if digest(inside(run, name)) != expected:
            raise ValueError("immutable input changed: " + name)
    return state


def _issue(run, state, role, feedback=None):
    if state["requests"] >= 5*state["max_revisions"] + 8:
        state.update(status="BUDGET_EXHAUSTED", pending=None)
        return _save(run, state)
    number = state["requests"] + 1
    request_id = f"q{number:04d}"
    source = read(run / "input.json")
    prompts = read(run / "prompts.json")
    evidence = []
    from .references import evidence as reference_evidence
    evidence.extend(reference_evidence(run))
    for image in source["images"]:
        evidence.append({"id": "image:" + image["id"], "path": image["path"],
                         "sha256": digest(inside(run, image["path"])), "kind": "source_image"})
    context = {"feedback": feedback, "current": state["current"], "accepted": state["accepted"]}
    if source.get("workflow") == "photo":
        context["validation_policy"] = "Review first render before reopening. An initial accept is provisional; final acceptance requires independent reopen and review of its images."
    if (run / "grounding.json").exists():
        context["grounding"] = read(run / "grounding.json")
        evidence.append({"id": "grounding", "path": "grounding.json",
                         "sha256": digest(run / "grounding.json"), "kind": "grounding_report"})
    if state["current"]:
        candidate = run / "revisions" / state["current"]
        verify(candidate)
        context["object_spec"] = read(candidate / "object.json")
        context["parent_sha256"] = digest(candidate / "object.json")
        context['patch_selectors']='Arrays support stable @id selectors, e.g. /links/@female_connector/shapes/@nose/material. Use these instead of counting array indices. Assumed properties may change only with allow_physics_change=true; original input properties remain immutable.'
        context['full_spec_required']=bool(state.get('force_full_spec'))
        for name, kind in (("object.obj", "geometry"), ("static-report.json", "static_geometry")):
            path = candidate / name
            evidence.append({"id": "candidate:" + name, "path": str(path.relative_to(run)),
                             "sha256": digest(path), "kind": kind})
        if (candidate / "texture-report.json").exists():
            for path in [candidate / "texture-report.json", *sorted((candidate / "textures").glob("*.png"))]:
                if path.stem.endswith(("-fill-mask", "-edit-mask")):
                    continue
                evidence.append({"id": "candidate:" + path.name, "path": str(path.relative_to(run)),
                                 "sha256": digest(path), "kind": "texture_report" if path.suffix == ".json" else "derived_image"})
        current_validations = [v for v in state["validations"] if v["revision"] == state["current"]]
        for validation in current_validations:
            root = inside(run, validation["path"])
            verify(root)
            report = read(root / "report.json")
            evidence.append({"id": validation["id"], "path": str((root / "report.json").relative_to(run)),
                             "sha256": digest(root / "report.json"), "kind": "simulator_report"})
            # Reopen repeats the same view protocol. Send its images and retain
            # all numeric reports without duplicating the earlier image set.
            for file in report.get("images", []) if validation == current_validations[-1] else []:
                path = inside(root, file)
                evidence.append({"id": validation["id"] + ":" + file,
                                 "path": str(path.relative_to(run)), "sha256": digest(path),
                                 "kind": "simulator_image"})
    context["generation_backends"] = ["sam3d"] if (run / "runtime.local.json").exists() else []
    request = {"request_id": request_id, "role": role, "source_input": source,
               "system_prompt": prompts["shared"] + "\n" + prompts[role],
               "context": context, "evidence": evidence,
               "reply_schema": {"construct": {"anyOf":[c.SPEC,c.PATCH]} if state["current"] and not state.get('force_full_spec') else c.SPEC, "review": c.REVIEW, "ground": c.GROUNDING}[role]}
    request["request_sha256"] = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    path = run / "requests" / (request_id + ".json")
    write(path, request)
    state.update(status="WAITING_FOR_AGENT", requests=number,
                 pending={"id": request_id, "path": str(path.relative_to(run)), "sha256": digest(path)})
    return _save(run, state)


def start(source, run, max_revisions=4, runtime=None):
    if not 1 <= max_revisions <= 32:
        raise ValueError("max_revisions must be 1..32")
    source, run = Path(source).resolve(), Path(run).resolve()
    data = c.validate_input(read(source))
    resolved_runtime = None
    if runtime:
        from .runtime import configuration
        resolved_runtime = configuration(runtime)
    # Resolve operator-supplied paths before creating a run. External input images
    # are copied, so future requests never depend on their original locations.
    images = []
    for image in data["images"]:
        path = (source.parent / image["path"]).resolve()
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raise ValueError("source image missing or unsupported: " + image["id"])
        images.append((image, path))
    run.mkdir(parents=True, exist_ok=False)
    for directory in ("inputs", "requests", "responses", "revisions", "validations", "reviews"):
        (run / directory).mkdir()
    for image, source_path in images:
        target = run / "inputs" / (image["id"] + source_path.suffix.lower())
        shutil.copyfile(source_path, target)
        image["path"] = str(target.relative_to(run))
    write(run / "input.json", data)
    if resolved_runtime:
        write(run / "runtime.local.json", resolved_runtime)
    shutil.copyfile(Path(__file__).with_name("prompts.json"), run / "prompts.json")
    hashes = {str(p.relative_to(run)): digest(p) for p in [run / "input.json", run / "prompts.json", *(run / "inputs").iterdir()]}
    if resolved_runtime:
        hashes["runtime.local.json"] = digest(run / "runtime.local.json")
    state = {"schema_version": "1.0", "status": "NEW", "max_revisions": max_revisions,
             "started_at": time.time(),
             "input_hashes": hashes, "requests": 0, "responses": 0, "revisions": 0,
             "current": None, "accepted": None, "pending": None, "validations": [], "producers": []}
    return _issue(run, state, "ground" if data.get("workflow") == "photo" else "construct")


def status(run):
    return _state(Path(run).resolve())


def submit(run, response):
    run = Path(run).resolve()
    with locked(run):
        state = _state(run)
        pending = state["pending"]
        if not pending:
            raise ValueError("no pending Agent request")
        request_path = inside(run, pending["path"])
        if digest(request_path) != pending["sha256"]:
            raise ValueError("pending request changed")
        request = read(request_path)
        reply = read(response)
        c.validate(reply, c.obj({"request_id": c.TEXT, "request_sha256": c.TEXT,
                               "producer": c.PRODUCER, "result": request["reply_schema"]}))
        if reply["request_id"] != request["request_id"] or reply["request_sha256"] != request["request_sha256"]:
            raise ValueError("stale or mismatched response")
        for entry in request["evidence"]:
            if digest(inside(run, entry["path"])) != entry["sha256"]:
                raise ValueError("evidence changed: " + entry["id"])
        result = reply["result"]
        patch_record = None
        if request["role"] == "construct":
            state.pop("provisional_review", None)
            if "parent_sha256" in result:
                from .revisions import apply_patch
                patch_record=result
                path=run/'revisions'/state['current']/'object.json'
                result=apply_patch(read(path),path,result)
            c.validate_spec(result, request["source_input"])
            state.pop('force_full_spec',None)
            if request['source_input'].get('schema_version')=='1.1':
                details=request['context'].get('grounding',{}).get('details',[])
                required={d['id'] for d in details if d['required']}
                bound={b['detail'] for b in result.get('detail_bindings',[])}
                if required-bound:raise ValueError('required observed details have no geometry bindings: '+str(sorted(required-bound)))
            from .references import validate_standards, records
            validate_standards(result, records(run))
            if any(s["kind"] == "generated_mesh" for l in result["links"] for s in l["shapes"]):
                if not (run / "runtime.local.json").is_file():
                    raise ValueError("generated_mesh requires --runtime with one model/Isaac launcher")
        elif request["role"] == "ground":
            c.validate_grounding(result, request["source_input"])
        else:
            _validate_review(run, state, request, result)
        # Store validated envelopes verbatim, preserving producer attribution.
        state["responses"] += 1
        response_path = run / "responses" / f"a{state['responses']:04d}.json"
        write(response_path, reply)
        state["producers"].append(reply["producer"])
        state["pending"] = None
        if request["role"] == "ground":
            write(run / "grounding.json", result)
            state["input_hashes"]["grounding.json"] = digest(run / "grounding.json")
            if result["status"] == "needs_input":
                state.update(status="WAITING_FOR_INPUT", questions=result["questions"])
                return _save(run, state)
            return _issue(run, state, "construct")
        if request["role"] == "construct":
            if state["revisions"] >= state["max_revisions"]:
                state["status"] = "BUDGET_EXHAUSTED"
                return _save(run, state)
            revision = f"r{state['revisions']+1:04d}"
            candidate = run / "revisions" / revision
            candidate.mkdir(exist_ok=False)
            write(candidate / "submitted-object.json", result)
            if patch_record:
                write(candidate/'patch.json',patch_record)
            if state['current']:
                from .revisions import compare
                write(candidate/'changes.json',compare(read(run/'revisions'/state['current']/'object.json'),result))
            write(candidate / "revision.json", {"id": revision, "parent": state["current"],
                  "response": str(response_path.relative_to(run)), "response_sha256": digest(response_path),
                  "producer": reply["producer"]})
            try:
                generated = {}
                for link in result["links"]:
                    for shape in link["shapes"]:
                        if shape["kind"] == "generated_mesh":
                            from .runtime import generate
                            generated[shape["id"]] = generate(run, candidate, shape)
                build(result, request["source_input"], candidate, generated, run=run)
            except Exception as exc:
                write(candidate / "build-error.json", {"error": str(exc)})
                manifest(candidate)
                state.update(revisions=state["revisions"]+1, status="BUILD_FAILED")
                return _save(run, state)
            manifest(candidate)
            state.update(revisions=state["revisions"]+1, current=revision)
            return _issue(run, state, "review")
        write(run / "reviews" / (request["request_id"] + ".json"),
              {"revision": state["current"], "producer": reply["producer"], **result})
        if result.get('restore_parent'):
            if result['decision']!='revise':raise ValueError('restore_parent requires revise decision')
            parent=read(run/'revisions'/state['current']/'revision.json')['parent']
            if not parent:raise ValueError('current revision has no parent to restore')
            verify(run/'revisions'/parent)
            write(run/'reviews'/(request['request_id']+'-rollback.json'),
                  {'from':state['current'],'to':parent,'reason':result['reason']})
            state['current']=parent
        if result["decision"] == "accept":
            if request["source_input"].get("workflow") == "photo":
                reports = [read(inside(run, v["path"]) / "report.json") for v in state["validations"]
                           if v["revision"] == state["current"]]
                if not reports or reports[-1].get("mode") != "independent_reopen":
                    state.update(status="AWAITING_REOPEN", provisional_review=request["request_id"])
                    return _save(run, state)
            state["accepted"] = state["current"]
            state["status"] = "ACCEPTED_FIXTURE" if any(p["kind"] == "fixture" for p in state["producers"]) else "ACCEPTED_CONSTRUCTION"
            state["final_evaluation"] = "NOT_EVALUATED"
            state["real_world"] = "NOT_EVALUATED"
            return _save(run, state)
        if result["decision"] == "stop":
            state.update(status="STOPPED", current=state["accepted"] or state["current"])
            return _save(run, state)
        if state["revisions"] >= state["max_revisions"]:
            state["status"] = "BUDGET_EXHAUSTED"
            return _save(run, state)
        return _issue(run, state, "construct", feedback=result)


def _validate_review(run, state, request, result):
    c.validate(result, c.REVIEW)
    requirements = {r["id"]: r for r in request["source_input"]["requirements"]}
    checks = {x["requirement"]: x for x in result["checks"]}
    if len(checks) != len(result["checks"]) or set(checks) != set(requirements):
        raise ValueError("review must cover every requirement exactly once")
    from .references import evidence as reference_evidence
    evidence = {x["id"]: x for x in [*request["evidence"], *reference_evidence(run)]}
    for key, check in checks.items():
        if set(check["evidence"]) - evidence.keys():
            raise ValueError("review refers to missing evidence")
        if check["status"] != "PASS":
            continue
        if requirements[key]["kind"] == "dimensional":
            static = read(run / "revisions" / state["current"] / "static-report.json")
            dimensions_ok=static.get("dimensions_check", {}).get("passed", bool(static.get('part_dimensions_checks')))
            dimensions_ok &= all(d['passed'] for d in static.get('part_dimensions_checks',[]))
            if "candidate:static-report.json" not in check["evidence"] or not dimensions_ok:
                raise ValueError("dimensional PASS requires successful current numeric dimensions check: " + key)
        elif requirements[key]["kind"] in {"visual","motion_visual"}:
            kinds = {evidence[x]["kind"] for x in check["evidence"]}
            if "simulator_image" not in kinds or (request["source_input"]["images"] and "source_image" not in kinds):
                raise ValueError("visual PASS requires source image and current render for requirement: " + key)
            if requirements[key]['kind']=='motion_visual':
                reports=[read(inside(run,evidence[x]['path'])) for x in check['evidence'] if evidence[x]['kind']=='simulator_report']
                if not any(any(m['requirement']==key and m.get('decoded_complete') and m.get('quality')!='SUSPECT_FLICKER' for m in report.get('motions',[])) for report in reports):
                    raise ValueError('motion visual PASS requires complete current motion evidence without unresolved flicker')
        else:
            supported = False
            for ref in check["evidence"]:
                entry = evidence[ref]
                if entry["kind"] != "simulator_report":
                    continue
                report = read(inside(run, entry["path"]))
                supported |= report.get("status") == "PASS" and any(
                    p["requirement"] == key and p["passed"] for p in report.get("probes", []))
            if not supported:
                raise ValueError("physical/functional PASS requires a matching current successful simulator probe")
    if result["decision"] == "accept" and any(
        r["required"] and checks[k]["status"] != "PASS" for k, r in requirements.items()
    ):
        raise ValueError("cannot accept unsatisfied required conditions")
    if result["decision"] == "accept":
        if read(run / "revisions" / state["current"] / "static-report.json")["status"] == "FAIL":
            raise ValueError("cannot accept failed static geometry/dimensions")
        current_reports = [read(inside(run, e["path"])) for e in evidence.values() if e["kind"] == "simulator_report"]
        if current_reports and current_reports[-1].get("status") == "FAIL":
            raise ValueError("cannot accept a candidate whose latest simulator validation failed")
        if request["source_input"].get("workflow") == "photo":
            source_ids = {e["id"] for e in evidence.values() if e["kind"] == "source_image"}
            cited = {e for check in result["checks"] for e in check["evidence"]}
            if source_ids - cited:
                raise ValueError("photo acceptance must cite coverage of every source image")
            if not current_reports or current_reports[-1].get("status") not in ("PASS", "PARTIAL"):
                raise ValueError("photo provisional acceptance requires successful current simulator evidence")


def simulate(run, launcher=None, gui=False, reopen=None):
    run = Path(run).resolve()
    with locked(run):
        state = _state(run)
        config = read(run / "runtime.local.json") if (run / "runtime.local.json").is_file() else None
        if config:
            if launcher and str(Path(launcher).resolve()) != config["launcher"]:
                raise ValueError("models and Isaac must use the same configured launcher")
            launcher = config["launcher"]
        if not launcher:
            raise ValueError("configure --runtime or supply an Isaac launcher")
        if not state["current"]:
            raise ValueError("no generated candidate")
        candidate = run / "revisions" / state["current"]
        verify(candidate)
        number = len(list((run / "validations").iterdir())) + 1
        validation_id = f"v{number:04d}"
        output = run / "validations" / validation_id
        command = [str(Path(launcher).resolve()), "WORKER_SNAPSHOT",
                   "--bundle", str(candidate), "--output", str(output)]
        if gui:
            command.append("--gui")
        if reopen:
            previous = next((x for x in state["validations"] if x["id"] == reopen), None)
            if not previous or previous["revision"] != state["current"]:
                raise ValueError("reopen requires a validation of current revision")
            previous_root = inside(run, previous["path"])
            verify(previous_root)
            stage = previous_root / "object.usda"
            if not stage.is_file():
                raise ValueError("previous validation produced no object.usda")
            command += ["--reopen", str(stage)]
        output.mkdir()
        # Freeze the executable adapter and its own module dependencies so the
        # validation remains reviewable after later code edits or relocation.
        snapshot = output / "worker_source" / "object_builder"
        snapshot.mkdir(parents=True)
        source_root = Path(__file__).parent
        for source in [*source_root.glob("*.py"), source_root / "prompts.json"]:
            shutil.copyfile(source, snapshot / source.name)
        command[1] = str(snapshot / "isaac_worker.py")
        write(output / "invocation.json", {"mode": "reopen" if reopen else "build", "revision": state["current"],
              "worker_sha256": digest(snapshot / "isaac_worker.py"),
              "source_files": {str(p.relative_to(output)): digest(p) for p in snapshot.iterdir()}})
        state.update(status="SIMULATING", pending=None)
        _save(run, state)
        started = time.monotonic()
        try:
            with (output / "worker.log").open("w") as log:
                from .runtime import environment
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         env=environment(),
                                         timeout=None if gui else 600)
            if not (output / "report.json").is_file():
                write(output / "report.json", {"status": "FAIL", "error": "worker produced no report", "exit_code": process.returncode})
            elif process.returncode != 0:
                report = read(output / "report.json")
                report.update(status="FAIL", exit_code=process.returncode)
                write(output / "report.json", report)
        except (OSError, subprocess.TimeoutExpired) as exc:
            write(output / "report.json", {"status": "FAIL", "error": str(exc)})
        invocation = read(output / "invocation.json")
        invocation["elapsed_s"] = time.monotonic() - started
        write(output / "invocation.json", invocation)
        manifest(output)
        state["validations"].append({"id": validation_id, "revision": state["current"], "path": str(output.relative_to(run))})
        return _issue(run, state, "review")


def revise(run, reason):
    run = Path(run).resolve()
    with locked(run):
        state = _state(run)
        if state["revisions"] >= state["max_revisions"]:
            raise ValueError("revision budget exhausted")
        return _issue(run, state, "construct", feedback={"operator_revision_reason": reason})


def search(run, query, catalog="national_standards"):
    from .references import execute
    run = Path(run).resolve()
    _state(run)
    return execute(run, "search_references", {"query": query, "catalog": catalog})


def fetch(run, url):
    from .references import execute
    run = Path(run).resolve()
    _state(run)
    return execute(run, "fetch_reference", {"url": url})


def auto(run):
    """Generate, render, ask Critic, and repeat within the frozen budgets."""
    from .agent import ask
    run = Path(run).resolve()
    if not (run / "runtime.local.json").is_file():
        raise ValueError("auto requires init --runtime")
    config = read(run / "runtime.local.json")
    def finish(state):
        if state.get("accepted") and read(run / "input.json").get("workflow") == "photo":
            from .delivery import export
            delivery = export(run)
            state["delivery"] = {k: str(Path(delivery[k]).relative_to(run)) for k in ("path", "archive")}
            return _save(run, state)
        return state
    while True:
        state = status(run)
        if state["status"] == "AWAITING_REOPEN":
            validations = [v for v in state["validations"] if v["revision"] == state["current"]]
            state = simulate(run, reopen=validations[-1]["id"])
        if state["status"] == "BUILD_FAILED":
            if state["revisions"] >= state["max_revisions"]:
                state.update(status="BUDGET_EXHAUSTED", pending=None)
                return _save(run, state)
            failure = read(run / "revisions" / f"r{state['revisions']:04d}" / "build-error.json")
            failed_dir = run / "revisions" / f"r{state['revisions']:04d}"
            details = [read(p).get("error", "")[-3000:] for p in failed_dir.glob("generated/*/report.json")]
            if details:
                failure["error"] += "\n" + "\n".join(details)
            state = revise(run, "Generation/compiler failure: " + failure["error"])
        if not state["pending"]:
            return finish(state)
        request = read(inside(run, state["pending"]["path"]))
        # Each new candidate must have current actual rendering before Critic.
        if request["role"] == "review" and not any(v["revision"] == state["current"] for v in state["validations"]):
            state = simulate(run)
            request = read(inside(run, state["pending"]["path"]))
        failures = sorted(run.glob(f"auto-{request['request_id']}-*-error.json"),
                          key=lambda p: read(p)["attempt"])
        correction = read(failures[-1])["error"] if failures else None
        completed_attempts = read(failures[-1])["attempt"] if failures else 0
        for attempt in range(completed_attempts, config["agent"].get("max_invalid_replies", 3)):
            try:
                reply = ask(run, request, config["agent"], correction)
                path = run / f"auto-{request['request_id']}-{attempt+1}.json"
                write(path, reply)
                state = submit(run, path)
                break
            except ValueError as exc:
                correction = str(exc)
                if correction.startswith('run budget exhausted'):
                    state=status(run);state.update(status='BUDGET_EXHAUSTED',error=correction)
                    return _save(run,state)
                write(run / f"auto-{request['request_id']}-{attempt+1}-error.json",
                      {"request_id":request["request_id"], "role":request["role"],
                       "attempt":attempt+1, "error":correction})
        else:
            state = status(run)
            if request['role']=='construct' and state['current'] and state.get('full_spec_fallback_for')!=state['current']:
                state.update(full_spec_fallback_for=state['current'],force_full_spec=True)
                _issue(run,state,'construct',feedback={'reason':'Invalid local edits exhausted bounded retries. Return a complete valid object specification; patch format is disabled for this request.',
                    'validation_error':correction,'preserve':'Input facts, previously verified contact geometry and all required observed details.'})
                continue
            state.update(status="AGENT_FAILED", error=correction)
            return _save(run, state)
        if state["status"] not in ("WAITING_FOR_AGENT", "BUILD_FAILED", "AWAITING_REOPEN"):
            return finish(state)
