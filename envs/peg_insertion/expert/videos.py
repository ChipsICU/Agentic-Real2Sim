"""Synchronized overview capture and MP4 export from recorded RGB frames.

Encoding runs after collection, so it cannot add physics steps or drop frames.
This module's export CLI does not require Isaac Sim.
"""

from ..paths import PACKAGE
import argparse
import json
from pathlib import Path
import shutil
import subprocess

FPS = 30
VIEWS = {
    "overview": (1280, 720),
    "camera_l": (640, 480),
    "camera_f": (640, 480),
    "camera_r": (640, 480),
}


def check_encoder():
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            raise RuntimeError(f"{command} is required to save episode videos")


def probe_video(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)["streams"][0]


def export_videos(episode, frames, status):
    check_encoder()
    episode = Path(episode)
    if not frames:
        raise ValueError("No recorded frames to export")
    count = len(frames)
    for i, frame in enumerate(frames):
        if frame["index"] != i or abs(frame["time_s"] - (i + 1) / FPS) > 1e-7:
            raise ValueError("Video frames must be contiguous at 30 Hz")
    for view in VIEWS:
        for i in range(count):
            if not (episode / "images" / f"{view}_{i:06d}_color.png").is_file():
                raise ValueError(f"Missing {view} frame {i}")
    directory = episode / "videos"
    directory.mkdir(exist_ok=True)
    manifest = dict(
        episode_status=status,
        fps=FPS,
        frame_count=count,
        duration_s=count / FPS,
        first_sample_time_s=frames[0]["time_s"],
        last_sample_time_s=frames[-1]["time_s"],
        frame_mapping="../frames.json",
        timestamp_note="Video frame i at i/30 s corresponds to frames.json[i].",
        views={},
    )
    for view, size in VIEWS.items():
        temporary = directory / f"{view}.partial.mp4"
        destination = directory / f"{view}.mp4"
        print(f"VIDEO encoding {view}: {count} frames", flush=True)
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(FPS),
                "-start_number",
                "0",
                "-i",
                str(episode / "images" / f"{view}_%06d_color.png"),
                "-frames:v",
                str(count),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "2",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(f"{view} video encoding failed: {result.stderr.strip()}")
        info = probe_video(temporary)
        if (
            int(info["nb_read_frames"]) != count
            or info["r_frame_rate"] != "30/1"
            or (info["width"], info["height"]) != size
            or abs(float(info["duration"]) - count / FPS) > 1 / FPS
        ):
            raise RuntimeError(f"Video verification failed for {view}: {info}")
        temporary.replace(destination)
        manifest["views"][view] = dict(file=destination.name, **info)
    temporary_manifest = directory / "manifest.tmp"
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary_manifest.replace(directory / "manifest.json")
    print(f"VIDEO saved: {directory}", flush=True)
    return manifest


class VideoCapture:
    def __init__(self, stage, episode):
        check_encoder()
        import omni.replicator.core as rep
        from pxr import UsdGeom
        from envs.peg_insertion.view import CAMERA_PATH

        self.episode = Path(episode)
        self.finalization_attempted = False
        self.product = rep.create.render_product(CAMERA_PATH, VIEWS["overview"])
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach(self.product)
        camera = UsdGeom.Camera.Get(stage, CAMERA_PATH).GetCamera()
        (self.episode / "overview_camera.json").write_text(
            json.dumps(
                dict(
                    path=CAMERA_PATH,
                    resolution=VIEWS["overview"],
                    fps=FPS,
                    world_from_usd_camera=[list(row) for row in camera.transform],
                    focal_length_mm=camera.focalLength,
                    horizontal_aperture_mm=camera.horizontalAperture,
                    vertical_aperture_mm=camera.verticalAperture,
                ),
                indent=2,
            )
            + "\n"
        )

    def capture(self, index):
        import numpy as np
        from PIL import Image

        pixels = np.asarray(self.annotator.get_data())
        if pixels.shape[:2] != VIEWS["overview"][::-1]:
            raise RuntimeError("Overview camera did not return a complete frame")
        directory = self.episode / "images"
        directory.mkdir(exist_ok=True)
        Image.fromarray(pixels[..., :3]).save(
            directory / f"overview_{index:06d}_color.png"
        )

    def finalize(self, frames, status):
        self.finalization_attempted = True
        return export_videos(self.episode, frames, status)

    def close(self):
        self.annotator.detach(self.product)
        self.product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rebuild the four MP4s from saved episode RGB frames"
    )
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    episode = args.episode.resolve()
    if not episode.is_relative_to(PACKAGE):
        parser.error("Episode must be under the repository")
    report = json.loads((episode / "report.json").read_text())
    frames = json.loads((episode / "frames.json").read_text())
    export_videos(episode, frames, report["status"])
