"""Adopted local-only SAM3D loading utilities. See reference_provenance.json.

These utilities are bundled here; importing AgentSim or another environment is not required.
"""
import gc
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def install_local_policy(request):
    """Retain the network block and deny Python writes to upstream/weight roots."""
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DIFFUSERS_OFFLINE="1", MODELSCOPE_OFFLINE="1")
    protected = [Path(request["root"]).resolve()]
    for key in ("sam_source", "sam_weights", "moge_weights", "dinov2_source", "trellis_weights", "text_weights", "rembg_weights"):
        if request.get(key):
            path = Path(request[key]).resolve()
            protected.append(path if path.is_dir() else path.parent)

    def check_write(path, dir_fd=None, follow=True):
        if isinstance(path, (str, bytes, os.PathLike)):
            selected = Path(os.fsdecode(path))
            if not selected.is_absolute() and dir_fd is not None and dir_fd >= 0:
                selected = Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / selected
            resolved = selected.resolve() if follow else selected.parent.resolve() / selected.name
            if any(resolved.is_relative_to(root) for root in protected):
                raise RuntimeError("writes to upstream source/weight roots are disabled")

    def local_only(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex"}:
            raise RuntimeError("network access is disabled for local object generation")
        if event == "open":
            flags = args[2] or 0
            if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
                check_write(args[0])
        elif event in {"os.remove", "os.rmdir"}:
            check_write(args[0], args[1], follow=False)
        elif event in {"os.mkdir", "os.chmod"}:
            check_write(args[0], args[2])
        elif event == "os.utime":
            check_write(args[0], args[3])
        elif event == "os.truncate":
            check_write(args[0])
        elif event in {"os.rename", "os.link"}:
            check_write(args[0], args[2])
            check_write(args[1], args[3])
        elif event == "os.symlink":
            check_write(args[1], args[2])

    sys.addaudithook(local_only)

def prepare_sam3d_config(request):
    """Override only a run-local YAML; leave the upstream loader and weights intact."""
    from omegaconf import OmegaConf

    source = Path(request["sam_weights"]) / "checkpoints"
    moge = Path(request["moge_weights"])
    dino = Path(request["dinov2_source"])
    if not (dino / "hubconf.py").is_file():
        raise ValueError("a local DINOv2 Torch Hub source is required")
    if not moge.is_file() or moge.stat().st_size == 0:
        raise ValueError("a nonempty local MoGe checkpoint is required")
    original = source / "pipeline.yaml"
    dino_sources = {p.relative_to(dino).as_posix(): sha(p) for p in sorted(dino.rglob("*.py"))}
    hashes = {"pipeline_yaml_sha256": sha(original), "moge_weights_sha256": sha(moge),
              "dinov2_source_sha256": hashlib.sha256(json.dumps(dino_sources, sort_keys=True).encode()).hexdigest()}
    if hashes != request["expected_local_model_inputs"]:
        raise ValueError("SAM3D config or MoGe weights changed since preflight")
    config = OmegaConf.load(original)
    if OmegaConf.select(config, "depth_model.model._target_") != "moge.model.v1.MoGeModel.from_pretrained":
        raise ValueError("unsupported SAM3D depth model; refusing an implicit loader replacement")
    original_model = OmegaConf.select(config, "depth_model.model.pretrained_model_name_or_path")
    config.depth_model.model.pretrained_model_name_or_path = str(moge.resolve())
    # Sam3dInference sets workspace_dir to this local checkpoints directory.
    # Each unchanged checkpoint/config is a read-only input via the audit policy.
    local_root = Path(request["output"]).parent / "sam3d-local"
    local_checkpoints = local_root / "checkpoints"
    local_checkpoints.mkdir(parents=True, exist_ok=False)
    edited_configs = {str(config[key]) for key in ("ss_generator_config_path", "slat_generator_config_path")}
    for entry in source.iterdir():
        if entry.name != "pipeline.yaml" and entry.name not in edited_configs:
            (local_checkpoints / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    effective = local_checkpoints / "pipeline.yaml"
    OmegaConf.save(config, effective)
    conditioner_configs = {}

    def local_dino(node):
        from omegaconf import DictConfig, ListConfig
        count = 0
        if isinstance(node, DictConfig):
            if node.get("_target_") == "sam3d_objects.model.backbone.dit.embedder.dino.Dino":
                node.repo_or_dir = str(dino.resolve())
                node.source = "local"
                node.setdefault("backbone_kwargs", {})
                node.backbone_kwargs.pretrained = False
                count += 1
            for value in node.values():
                count += local_dino(value)
        elif isinstance(node, ListConfig):
            for value in node:
                count += local_dino(value)
        return count

    for key in ("ss_generator_config_path", "slat_generator_config_path"):
        relative = Path(config[key])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("conditioner configuration must be local to checkpoints")
        original_conditioner = source / relative
        conditioner = OmegaConf.load(original_conditioner)
        count = local_dino(conditioner)
        if count == 0:
            raise ValueError("expected DINOv2 conditioner was not found")
        local_path = local_checkpoints / relative
        OmegaConf.save(conditioner, local_path)
        conditioner_configs[str(relative)] = {"source_sha256": sha(original_conditioner),
                                              "effective_sha256": sha(local_path), "local_dino_nodes": count}
    provenance = {**hashes, "effective_pipeline_yaml_sha256": sha(effective),
                  "original_moge_model": original_model,
                  "override": "depth_model.model.pretrained_model_name_or_path",
                  "local_moge_checkpoint": "explicit CLI moge_weights file (SHA256 above)",
                  "effective_config": "sam3d-local/checkpoints/pipeline.yaml",
                  "conditioner_configs": conditioner_configs,
                  "dino_loading": "local source, pretrained=False; strict encoder checkpoint load remains upstream",
                  "upstream_config_modified": False, "network_disabled": True}
    (local_root.parent / "model-loading.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"stage": "local_sam3d_config_prepared", **provenance}), flush=True)
    return local_root

def install_stage_cache_policy():
    """Release inactive Torch reservations before native spconv allocations.

    The upstream patch captures this context manager at import time. Replace the
    process-local function before importing Sam3dInference; no upstream file or
    tensor/model configuration changes. Offload order remains upstream-defined.
    """
    import torch
    from embodied_gen.data import utils

    original = utils.model_device_ctx

    @contextmanager
    def release_inactive_cache(*models, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        with original(*models, **kwargs):
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            print(json.dumps({"stage": "model_stage_enter", "models": [type(m).__name__ for m in models if m is not None],
                              "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                              "cuda_reserved_bytes": torch.cuda.memory_reserved(), "cuda_free_bytes": free}), flush=True)
            try:
                yield
            finally:
                # original's finally moves the modules back to CPU next.
                pass
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({"stage": "model_stage_offloaded", "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                          "cuda_reserved_bytes": torch.cuda.memory_reserved()}), flush=True)

    utils.model_device_ctx = release_inactive_cache
