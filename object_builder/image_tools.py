"""Bounded local photo inspection, with no simulator or model dependencies.

Previews are working material, never new observations or accepted candidates.
Every operation records the source hash, coordinates and derived files.
"""
import math
import subprocess
from pathlib import Path

from . import contracts as c
from .io_utils import digest, inside, manifest, read, write, verify


TOOLS = [
    {"type":"function","function":{"name":"record_motion","description":"Record a bounded real RTX joint cycle of the current candidate for diagnosis. This is kinematic appearance evidence, not a force/contact test.",
       "parameters":c.obj({"view":c.VIEW,"motion":c.MOTION})}},
    {"type":"function","function":{"name":"analyze_motion","description":"Read saved temporal diagnostics from a current validation, including suspicious frames. Does not create or invent video evidence.",
       "parameters":c.obj({"validation_id":c.ID})}},
    {"type":"function","function":{"name":"render_probe","description":"Render one named closeup of the current candidate in real Isaac, with an optional material override. Bounded diagnostic only, not accepted candidate evidence.",
       "parameters":c.obj({"view":c.VIEW,"material_override":c.MATERIAL,
                            "render_profile":{"enum":["default","transmissive"]}},optional=("material_override","render_profile"))}},
    {"type":"function","function":{"name":"inspect_mesh","description":"Inspect named candidate meshes, their roles, topology, bounds, normal policy and bindings. Static evidence only.",
       "parameters":c.obj({"shape_ids":c.array(c.ID,1,32)})}},
    {"type":"function","function":{"name":"fit_reference_camera","description":"Fit photo camera using at least six observed 2D/3D landmark correspondences. uv uses full EXIF-oriented image coordinates. Returns residual and overlay; rejected fit is not a matched view.",
       "parameters":c.obj({"evidence_id":c.TEXT,"landmarks":c.array(c.obj({"uv":c.UV2,"point_m":c.VEC3}),6,40),"max_rms_px":c.POS})}},
    {"type": "function", "function": {
        "name": "inspect_image",
        "description": "Zoom into an attached source, texture or render. Bounds use EXIF-oriented source fractions (x right, y down). Returns a clean crop with coordinate ticks outside the image and exact pixel mapping. Cite the original evidence ID, not this derived preview.",
        "parameters": c.obj({"evidence_id": c.TEXT, "min_uv": c.UV2, "max_uv": c.UV2})}},
    {"type": "function", "function": {
        "name": "preview_texture",
        "description": "Test perspective corners, green cleanup and removal regions with the exact texture compiler, before committing geometry or starting Isaac. Returns a speculative texture and edit mask. Inspect for seams, duplicated features and background contamination, then use the same checked definition in the final spec. This does not validate 3D appearance.",
        "parameters": c.obj({"texture": c.TEXTURE})}},
]


def execute(run, request, name, arguments):
    """Return a JSON record and paths to bounded image-tool results."""
    from PIL import Image, ImageDraw, ImageOps
    run = Path(run)
    schema = next((t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name), None)
    if schema is None:
        raise ValueError("unknown image tool")
    root = run / "image_tools"
    root.mkdir(exist_ok=True)
    out = root / f"t{len(list(root.iterdir()))+1:04d}"
    out.mkdir(exist_ok=False)
    record = {"request_id": request["request_id"], "tool": name, "arguments": arguments,
              "kind": "working_preview", "images": []}
    try:
        c.validate(arguments, schema)
        if name == "analyze_motion":
            root=inside(run,'validations/'+arguments['validation_id'])
            report=read(root/'report.json')
            current=request['context'].get('object_spec')
            if not current or report.get('object_sha256')!=digest(run/'revisions'/request['context']['current']/'object.json'):
                raise ValueError('motion analysis requires current candidate evidence')
            record.update(source_evidence=arguments['validation_id'],motions=report.get('motions',[]))
        elif name in {"render_probe","record_motion"}:
            import shutil
            from .runtime import environment
            revision=request['context'].get('current')
            if not revision:raise ValueError('render probe needs a built candidate')
            candidate=run/'revisions'/revision;verify(candidate)
            bundle=out/'bundle';shutil.copytree(candidate,bundle)
            spec=read(bundle/'object.json');spec['views']=[arguments['view']]
            if 'render_profile' in arguments:spec['render_profile']=arguments['render_profile']
            spec.pop('motions',None);spec.pop('mating_tests',None)
            if name=='record_motion':
                if arguments['motion']['view']!=arguments['view']['id']:raise ValueError('motion and view IDs differ')
                spec['motions']=[arguments['motion']]
            if 'material_override' in arguments:
                material=arguments['material_override']
                if material['id'] not in {m['id'] for m in spec['materials']}:raise ValueError('override material does not exist')
                spec['materials']=[material if m['id']==material['id'] else m for m in spec['materials']]
                geometry=read(bundle/'geometry.json')
                photo=read(bundle/'texture-report.json').get('textures',{}) if (bundle/'texture-report.json').exists() else {}
                for mesh in geometry['meshes']:
                    if mesh['material']!=material['id'] or mesh.get('texture_alpha'):
                        continue
                    mesh.pop('texture_file',None);mesh.pop('texture_files',None)
                    channels=dict(material.get('maps',{}))
                    if material.get('texture'):channels.setdefault('base_color',material['texture'])
                    if channels:
                        if not mesh.get('uv'):raise ValueError('mapped material override requires existing UV coordinates')
                        if set(channels.values())-photo.keys():raise ValueError('override references a texture absent from the candidate')
                        mesh['texture_files']={key:photo[tid]['texture_file'] for key,tid in channels.items()}
                write(bundle/'geometry.json',geometry)
            write(bundle/'object.json',spec);manifest(bundle)
            config=read(run/'runtime.local.json');target=out/'render'
            snapshot=out/'worker_source'/'object_builder';snapshot.mkdir(parents=True)
            for path in Path(__file__).parent.glob('*.py'):
                shutil.copyfile(path,snapshot/path.name)
            record['worker_source_sha256']={p.name:digest(p) for p in snapshot.glob('*.py')}
            command=[config['launcher'],str((snapshot/'isaac_worker.py').resolve()),'--bundle',str(bundle.resolve()),'--output',str(target.resolve()),'--visual-only','--probe-view',arguments['view']['id']]
            with (out/'worker.log').open('w') as log:
                completed=subprocess.run(command,env=environment(),stdout=log,stderr=subprocess.STDOUT,timeout=600)
            if completed.returncode:raise ValueError('render probe failed; see retained worker.log')
            result=read(target/'report.json')
            record.update(source_evidence='candidate:static-report.json',report=result,
                          images=[str((target/f).relative_to(run)) for f in result['images']])
        elif name == "inspect_mesh":
            from .diagnostics import inspect_mesh
            record.update(inspect_mesh(run,request,arguments),source_evidence='candidate:static-report.json')
        elif name == "fit_reference_camera":
            from .diagnostics import fit_camera
            item=next((e for e in request['evidence'] if e['id']==arguments['evidence_id'] and e['kind']=='source_image'),None)
            if not item:raise ValueError('camera fitting requires original source image')
            path=inside(run,item['path'])
            if digest(path)!=item['sha256']:raise ValueError('camera source changed')
            result=fit_camera(path,arguments,out)
            result['camera']['source_image']=item['id'].split(':',1)[1]
            record.update(result,source_evidence=item['id'],source_sha256=item['sha256'])
            record['images']=[str((out/'fit-overlay.png').relative_to(run))]
        elif name == "inspect_image":
            item = next((e for e in request["evidence"] if e["id"] == arguments["evidence_id"]
                         and e["kind"] in {"source_image", "derived_image", "simulator_image"}), None)
            if item is None:
                raise ValueError("inspect_image requires an attached image evidence ID")
            path = inside(run, item["path"])
            if digest(path) != item["sha256"]:
                raise ValueError("inspection source changed")
            low, high = arguments["min_uv"], arguments["max_uv"]
            if any(a >= b for a, b in zip(low, high)):
                raise ValueError("inspection bounds must have positive area")
            with Image.open(path) as raw:
                source = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = source.size
            box = [math.floor(low[0]*(w-1)), math.floor(low[1]*(h-1)),
                   min(w, math.ceil(high[0]*(w-1))+1), min(h, math.ceil(high[1]*(h-1))+1)]
            crop = source.crop(box)
            original_size = list(crop.size)
            crop.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            # Tick labels occupy a separate margin; source pixels stay clean.
            frame = Image.new("RGB", (crop.width+76, crop.height+64), "white")
            frame.paste(crop, (68, 48))
            draw = ImageDraw.Draw(frame)
            for step in range(5):
                t = step/4
                x = round(t*(crop.width-1)); y = round(t*(crop.height-1))
                u = (box[0]+t*(original_size[0]-1))/(w-1)
                v = (box[1]+t*(original_size[1]-1))/(h-1)
                draw.text((max(68, min(frame.width-48, 68+x-18)), 26), f"{u:.4f}", fill="black")
                draw.text((3, 48+y-5), f"{v:.4f}", fill="black")
            draw.text((68, 5), "source u ->, v down; ticks are outside the crop", fill="black")
            frame.save(out / "crop.png")
            record.update(source_evidence=item["id"], source_sha256=item["sha256"],
                          source_size_px=[w,h], crop_box_xyxy_px=box,
                          crop_size_px=original_size, display_crop_size_px=list(crop.size),
                          display_origin_px=[68,48],
                          coordinate_mapping="source x=x0+crop_u*(crop_width-1), y=y0+crop_v*(crop_height-1); source u=x/(W-1), v=y/(H-1); panel v=1-texture y fraction")
            record["images"] = [str((out / "crop.png").relative_to(run))]
        else:
            from .photo import textures
            texture = arguments["texture"]
            source = request["source_input"]
            c.validate_texture(texture, source)
            evidence = next((e for e in request["evidence"] if e["id"] == "image:"+texture["image"]
                             and e["kind"] == "source_image"), None)
            if evidence is None or digest(inside(run, evidence["path"])) != evidence["sha256"]:
                raise ValueError("texture preview source is absent or changed")
            reports = textures({"textures": [texture]}, source, out, run)
            record.update(texture_report=reports[texture["id"]], source_evidence=evidence["id"])
            record["images"] = [str((out / "textures" / (texture["id"]+suffix)).relative_to(run))
                                for suffix in (".png", "-edit-mask.png")]
        record["status"] = "PREVIEW"
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        record.update(status="ERROR", error=str(exc), images=[])
    write(out / "operation.json", record)
    manifest(out)
    return record
