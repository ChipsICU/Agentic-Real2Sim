"""One configured Python runtime for models and Isaac, in separate processes."""
import os
from pathlib import Path
import subprocess

from . import contracts as c
from .io_utils import read, write, digest
from .references import CONFIG as EXTERNAL_CONFIG

SCHEMA = c.obj({
    "launcher": c.TEXT,
    "model_site": c.TEXT,
    "generator": c.obj({"root": c.TEXT, "sam_source": c.TEXT, "sam_weights": c.TEXT,
                        "moge_weights": c.TEXT, "dinov2_source": c.TEXT}),
    "agent": c.obj({"base_url": c.TEXT, "model": c.TEXT, "critic_model": c.TEXT,
                    "key_env": c.TEXT, "timeout_s": c.POS, "max_tokens": {"type": "integer", "minimum": 256},
                    "image_max_edge": {"type": "integer", "minimum": 256, "maximum": 4096},
                    "image_tool_budget": {"type": "integer", "minimum": 0, "maximum": 24},
                    "max_api_calls": {"type":"integer","minimum":1,"maximum":1000},
                    "max_run_seconds": {"type":"number","minimum":30,"maximum":86400},
                    "max_invalid_replies": {"type": "integer", "minimum": 1, "maximum": 5}},
                   optional=("critic_model", "timeout_s", "max_tokens", "max_invalid_replies", "image_max_edge", "image_tool_budget", "max_api_calls", "max_run_seconds")),
    "external": EXTERNAL_CONFIG,
}, optional=("external",))


def configuration(path):
    path = Path(path).resolve()
    config = read(path)
    c.validate(config, SCHEMA)
    for key in ("launcher", "model_site"):
        config[key] = str((path.parent / config[key]).resolve())
    for key in config["generator"]:
        config["generator"][key] = str((path.parent / config["generator"][key]).resolve())
    if not Path(config["launcher"]).is_file() or not os.access(config["launcher"], os.X_OK):
        raise ValueError("runtime launcher is not executable")
    # Installed model packages belong under this environment, never another venv.
    env_root = Path(config["launcher"]).parent.parent
    site = Path(config["model_site"])
    if not site.is_relative_to(env_root):
        raise ValueError("model_site must be installed inside the configured runtime environment")
    if site.exists() and list(site.glob("*.pth")):
        raise ValueError("model_site must not activate other environments through .pth files")
    return config


def environment():
    env = dict(os.environ)
    env.update(PYTHONPATH="", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMNI_KIT_ACCEPT_EULA="YES")
    env.pop("PYTHONEXE", None)  # Isaac python.sh must not silently switch interpreters.
    return env


def generate(run, candidate, shape):
    config = read(run / "runtime.local.json")
    output = candidate / "generated" / shape["id"]
    output.mkdir(parents=True, exist_ok=False)
    source = read(run / "input.json")
    images = {item["id"]: item["path"] for item in source["images"]}
    gen = shape["generation"]
    job = {"backend": gen["backend"], "seed": gen["seed"], "image": images[gen["image"]],
           "mask": images.get(gen.get("mask")), "size_m": shape["size_m"]}
    write(output / "request.json", job)
    snapshot = output / "worker_source" / "object_builder"
    snapshot.mkdir(parents=True)
    import shutil
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(source, snapshot / source.name)
    worker = snapshot / "model_worker.py"
    write(output / "invocation.json", {"worker_sha256": digest(worker), "runtime_policy": "same configured launcher as Isaac",
                                      "source_files": {p.name:digest(p) for p in snapshot.iterdir()}})
    with (output / "worker.log").open("w") as log:
        result = subprocess.run([config["launcher"], str(worker), "--runtime", str(run / "runtime.local.json"),
             "--run", str(run), "--request", str(output / "request.json"), "--output", str(output)],
             env=environment(), stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode != 0 or not (output / "mesh.json").is_file():
        raise ValueError("model generation failed; retained log: " + str(output.relative_to(run) / "worker.log"))
    report = read(output / "report.json")
    if report.get("status") != "GENERATED":
        raise ValueError("generator did not produce a checked mesh")
    return read(output / "mesh.json")


def doctor(path):
    config = configuration(path)
    worker = Path(__file__).with_name("model_worker.py")
    proc = subprocess.run([config["launcher"], str(worker), "--runtime", str(Path(path).resolve()), "--doctor"],
                          env=environment(), text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise ValueError(proc.stderr[-3000:] or proc.stdout[-3000:])
    import json
    return json.loads(proc.stdout.strip().splitlines()[-1])
