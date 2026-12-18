"""Bounded-memory synchronized video and lossless depth capture for datasets."""

from pathlib import Path
import io
import json
import subprocess
import zipfile
import numpy as np
from .videos import VIEWS, FPS, probe_video, check_encoder


class CompactCapture:
    def __init__(self, stage, output, streams):
        import omni.replicator.core as rep
        from envs.peg_insertion.view import CAMERA_PATH
        from robots.split_aloha.cameras import camera_path
        from envs.peg_insertion.scene import matrix

        check_encoder()
        self.output = Path(output)
        self.streams = streams
        self.directory = self.output / "videos"
        self.directory.mkdir()
        self.product = rep.create.render_product(CAMERA_PATH, VIEWS["overview"])
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        self.encoders = {}
        self.depth = zipfile.ZipFile(
            self.output / "depth.npz",
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=1,
            allowZip64=True,
        )
        self.calibration = (self.output / "calibration.jsonl").open("w")
        self.stage = stage
        self.camera_path = camera_path
        self.matrix = matrix
        self.frames = 0
        self.finalization_attempted = False
        self.closed = False
        for name, (w, h) in VIEWS.items():
            self.encoders[name] = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{w}x{h}",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "1",
                    "-movflags",
                    "+faststart",
                    str(self.directory / f"{name}.partial.mp4"),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        (self.output / "camera_settings.json").write_text(
            json.dumps(streams.settings, indent=2) + "\n"
        )

    def capture(self, index):
        if index != self.frames:
            raise RuntimeError("Non-contiguous compact capture")
        for name, size in VIEWS.items():
            arr = (
                np.asarray(self.annotator.get_data())
                if name == "overview"
                else self.streams.latest[(name, "color")]
            )
            if arr.shape[:2] != size[::-1]:
                raise RuntimeError(f"Incomplete {name} frame {arr.shape}")
            self.encoders[name].stdin.write(
                np.ascontiguousarray(arr[..., :3]).tobytes()
            )
        for name in ("camera_l", "camera_f", "camera_r"):
            data = io.BytesIO()
            np.save(
                data,
                self.streams.latest[(name, "depth")].astype(np.float32),
                allow_pickle=False,
            )
            self.depth.writestr(f"{name}_{index:06d}.npy", data.getbuffer())
        from pxr import UsdGeom

        # Fixed top camera uses USD; moving wrists use the measured link transform
        # supplied by runtime, not stale USD transforms while Fabric is active.
        self.calibration.write(
            json.dumps(
                {
                    "index": index,
                    "time_s": self.streams.last_time,
                    "world_from_usd_camera": getattr(self, "camera_poses", {}),
                }
            )
            + "\n"
        )
        self.frames += 1

    def finalize(self, frames, status):
        self.finalization_attempted = True
        self.depth.close()
        self.calibration.close()
        manifest = dict(
            episode_status=status,
            fps=FPS,
            frame_count=self.frames,
            duration_s=self.frames / FPS,
            format="compact-v1",
            depth="depth.npz",
            depth_units="metres; float32 optical-axis depth, nonfinite pixels have no return",
            calibration="calibration.jsonl",
            camera_transform_convention="4x4 column-vector world_from_usd_camera; camera looks along -Z",
            views={},
        )
        for name, process in self.encoders.items():
            process.stdin.close()
            errors = process.stderr.read().decode()
            code = process.wait()
            if code:
                raise RuntimeError(f"{name} encoder failed: {errors}")
            source = self.directory / f"{name}.partial.mp4"
            info = probe_video(source)
            if (
                int(info["nb_read_frames"]) != self.frames
                or info["r_frame_rate"] != "30/1"
            ):
                raise RuntimeError(f"Incorrect video frame count: {name}")
            source.replace(self.directory / f"{name}.mp4")
            manifest["views"][name] = dict(file=f"{name}.mp4", **info)
        (self.directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        self.closed = True
        return manifest

    def close(self):
        if not self.closed:
            self.depth.close()
            self.calibration.close()
            for p in self.encoders.values():
                if p.poll() is None:
                    p.stdin.close()
                    p.wait()
        self.annotator.detach(self.product)
        self.product.destroy()
