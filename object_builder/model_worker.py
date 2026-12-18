"""SAM3D model adapter launched by the same Python runtime as the Isaac worker."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import traceback

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from object_builder.io_utils import read, write, inside, digest


def bootstrap(config):
    # This is an installed dependency directory inside the chosen environment,
    # not a sys.path entry in a second virtualenv. No .pth files are executed.
    site = Path(config["model_site"]).resolve()
    if not site.is_dir() or list(site.glob("*.pth")):
        raise ValueError("install model dependencies into model_site; .pth activation is prohibited")
    sys.path.insert(0, str(site))
    root = config["generator"]
    sys.path[:0] = [root["root"], root["sam_source"]]


def probe(config):
    import importlib
    import numpy, torch, trimesh
    from embodied_gen.models.sam3d import Sam3dInference
    libraries = {}
    for name in ("torch", "numpy", "trimesh", "kaolin", "pytorch3d", "spconv", "gsplat", "nvdiffrast"):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(Path(config["model_site"]).resolve()):
            raise ValueError("model dependency came from outside the configured installation: " + name)
        libraries[name] = getattr(module, "__version__", "unknown")
    return {"status": "IMPORTS_PASS", "python_executable": sys.executable, "python_prefix": sys.prefix,
            "libraries": libraries, "cuda_available": torch.cuda.is_available(), "inference": "NOT_EVALUATED"}


def generate(config, run, job, output):
    import gc
    import numpy as np
    import torch
    import trimesh
    from PIL import Image
    from object_builder.sam3d_support import install_local_policy, prepare_sam3d_config, install_stage_cache_policy
    source = Image.open(inside(run, job["image"])).convert("RGBA")
    if job.get("mask"):
        mask = Image.open(inside(run, job["mask"])).convert("L")
        if mask.size != source.size:
            raise ValueError("segmentation mask and image sizes differ")
        source.putalpha(mask)
    alpha = np.asarray(source)[:,:,3]
    if not np.any(alpha > 127) or not np.any(alpha < 128):
        raise ValueError("SAM3D requires a foreground segmentation (RGBA or an explicit mask); no rectangular proxy")
    source.save(output / "conditioning.png")
    roots = config["generator"]
    weights = Path(roots["sam_weights"]) / "checkpoints"
    if not (weights / "pipeline.yaml").is_file():
        raise ValueError("SAM3D local weights missing; no implicit download")
    with tempfile.TemporaryDirectory(prefix="object-sam3d-") as scratch:
        scratch = Path(scratch)
        request = {**roots, "output": str(scratch / "output"), "root": roots["root"]}
        dino = Path(roots["dinov2_source"])
        source_hashes = {p.relative_to(dino).as_posix(): digest(p) for p in sorted(dino.rglob("*.py"))}
        request["expected_local_model_inputs"] = {
            "pipeline_yaml_sha256": digest(weights / "pipeline.yaml"),
            "moge_weights_sha256": digest(roots["moge_weights"]),
            "dinov2_source_sha256": hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()}
        install_local_policy(request)
        local_config = prepare_sam3d_config(request)
        install_stage_cache_policy()
        from embodied_gen.models.sam3d import Sam3dInference
        from loguru import logger
        logger.add(sys.stderr, level="INFO")
        model = Sam3dInference(local_dir=str(local_config))
        with torch.inference_mode():
            result = model.run(source, seed=job["seed"])
        mesh = result.get("glb")
        if not isinstance(mesh, trimesh.Trimesh) or mesh.visual.kind != "vertex":
            raise ValueError("SAM3D returned no colored mesh")
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError("SAM3D produced empty/nonfinite geometry")
        mesh.export(output / "raw-model.glb")
        loading = read(scratch / "model-loading.json")
        del model, result
        gc.collect(); torch.cuda.empty_cache()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)[:,[0,2,1]] * [1,-1,1]
    span = np.ptp(vertices, axis=0)
    if np.any(span < 1e-8):
        raise ValueError("degenerate model extent")
    vertices = (vertices-(vertices.min(0)+vertices.max(0))/2) * (np.asarray(job["size_m"])/span)
    # Remove zero-area triangles before static compiler validation; retain the
    # exact raw model and disclose this deterministic postprocessing.
    faces = np.asarray(mesh.faces, dtype=np.int64)
    tri = vertices[faces]
    valid = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-14
    cleaned = int((~valid).sum()); faces = faces[valid]
    if not len(faces):
        raise ValueError("generated mesh has no nondegenerate faces")
    colors = np.asarray(mesh.visual.vertex_colors)[:,:3]/255.
    write(output / "mesh.json", {"vertices_m": vertices.tolist(), "triangles": faces.tolist(), "colors_srgb": colors.tolist()})
    report = {"status": "GENERATED", "backend": "SAM3D", "seed": job["seed"],
              "python_executable": sys.executable, "python_prefix": sys.prefix,
              "model_input_hashes": loading, "vertices": len(vertices), "triangles": len(faces),
              "removed_degenerate_triangles": cleaned, "target_size_m": job["size_m"],
              "frame_conversion": "SAM3D GLB Y-up to Z-up (x,-z,y), centred and axis-scaled to explicit target size",
              "appearance": "predicted vertex colors", "physics": "NOT_EVALUATED",
              "agent_review": "PENDING", "raw_glb_sha256": digest(output / "raw-model.glb")}
    write(output / "report.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True, type=Path)
    p.add_argument("--doctor", action="store_true")
    p.add_argument("--run", type=Path); p.add_argument("--request", type=Path); p.add_argument("--output", type=Path)
    args = p.parse_args()
    config = read(args.runtime)
    # doctor receives an operator config; execution receives its resolved snapshot.
    for key in ("model_site", "launcher"):
        config[key] = str((args.runtime.resolve().parent / config[key]).resolve())
    for key in config["generator"]:
        config["generator"][key] = str((args.runtime.resolve().parent / config["generator"][key]).resolve())
    try:
        bootstrap(config)
        if args.doctor:
            print(json.dumps(probe(config))); return
        generate(config, args.run.resolve(), read(args.request), args.output.resolve())
    except Exception:
        error = traceback.format_exc()
        if args.output:
            write(args.output / "report.json", {"status": "FAIL", "error": error,
                  "python_executable": sys.executable, "python_prefix": sys.prefix})
        print(error, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
