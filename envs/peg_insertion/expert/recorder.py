"""Atomic episode output; failed trials are retained and never labelled expert successes."""

import hashlib
import shutil
import json
from pathlib import Path
import numpy as np
from envs.peg_insertion.paths import PACKAGE, ENVIRONMENTS, CONFIG


def hashes(roots):
    result = {}
    for root in roots:
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                h = hashlib.sha256()
                with path.open("rb") as f:
                    for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                        h.update(block)
                result[str(path.relative_to(PACKAGE))] = h.hexdigest()
    return result


class Recorder:
    def __init__(self, out, cfg, inputs):
        self.out, self.cfg, self.inputs = out, cfg, inputs
        self.rows = []
        self.frames = []
        self.events = []
        self.render_states = []
        self.link_paths = []
        sources = [
            PACKAGE / "envs/peg_insertion/__main__.py",
            Path(cfg.get("_source_config", CONFIG)),
            PACKAGE / "requirements-isaac.txt",
        ]
        for directory in ("envs", "env_cfg", "scripts", "robots"):
            sources.extend(
                p
                for p in (PACKAGE / directory).rglob("*")
                if p.suffix in (".py", ".sh", ".json", ".yml") and "__pycache__" not in p.parts
            )
        relative_sources = {str(p.relative_to(PACKAGE)): p for p in sources}
        snapshot_cfg = dict(cfg)
        snapshot_cfg.pop("_source_config", None)
        for key in ("table", "task"):
            snapshot_cfg[key] = str(Path(cfg[key]).relative_to(PACKAGE))
        self.report = {
            "status": "RUNNING",
            "config": snapshot_cfg,
            "input_sha256": inputs,
            "policy": "left arm and original gripper actuators only",
            "cameras": False,
            "physics_hz": 240,
            "control_hz": 30,
            "code_sha256": {
                name: hashlib.sha256(p.read_bytes()).hexdigest()
                for name, p in relative_sources.items()
            },
        }
        (out / "sources").mkdir()
        for name, source in relative_sources.items():
            target = out / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        (out / "config.json").write_text(json.dumps(snapshot_cfg, indent=2) + "\n")
        self.save_report()

    def save_report(self):
        tmp = self.out / "report.tmp"
        tmp.write_text(
            json.dumps(
                self.report,
                indent=2,
                ensure_ascii=False,
                default=lambda value: (
                    value.item() if isinstance(value, np.generic) else value.tolist()
                ),
            )
            + "\n"
        )
        tmp.replace(self.out / "report.json")

    def finish(self, status, checks=None, error=None):
        self.report.update(
            status=status,
            checks=checks or {},
            error=error,
            events=self.events,
            physics_samples=len(self.rows),
            camera_frames=len(self.frames),
        )
        if self.rows:
            keys = self.rows[0].keys()
            np.savez_compressed(
                self.out / "trajectory.npz",
                **{k: np.asarray([r[k] for r in self.rows]) for k in keys}
            )
        if self.render_states:
            np.savez_compressed(
                self.out / "render_states.npz",
                link_paths=np.asarray(self.link_paths),
                link_poses=np.asarray(self.render_states),
            )
        (self.out / "frames.json").write_text(json.dumps(self.frames, indent=2) + "\n")
        self.save_report()
