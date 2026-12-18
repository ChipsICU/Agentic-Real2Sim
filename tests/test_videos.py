"""Check real H.264 encoding/decoding and rejection of inconsistent frames."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image

from envs.peg_insertion.expert.videos import VIEWS, export_videos


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg"
)
class VideoTest(unittest.TestCase):
    def test_round_trip_and_missing_frame(self):
        with tempfile.TemporaryDirectory(
            dir=Path(__file__).parent, prefix="check_video_"
        ) as tmp:
            episode = Path(tmp)
            (episode / "images").mkdir()
            frames = [dict(index=i, time_s=(i + 1) / 30) for i in range(4)]
            for name, size in VIEWS.items():
                for i in range(4):
                    Image.new("RGB", size, (40 + i * 50, 80, 120)).save(
                        episode / "images" / f"{name}_{i:06d}_color.png"
                    )
            manifest = export_videos(episode, frames, "SUCCESS")
            self.assertEqual(len(manifest["views"]), 4)
            self.assertEqual(
                json.loads((episode / "videos/manifest.json").read_text()), manifest
            )
            for name, (width, height) in VIEWS.items():
                raw = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(episode / "videos" / f"{name}.mp4"),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-threads",
                        "1",
                        "pipe:1",
                    ],
                    check=True,
                    capture_output=True,
                ).stdout
                decoded = np.frombuffer(raw, np.uint8).reshape(4, height, width, 3)
                self.assertGreater(
                    float(decoded[-1, ..., 0].mean() - decoded[0, ..., 0].mean()), 140
                )
            (episode / "images/camera_r_000003_color.png").unlink()
            with self.assertRaisesRegex(ValueError, "Missing camera_r frame 3"):
                export_videos(episode, frames, "FAILED")
            frames[2]["time_s"] += 0.05
            with self.assertRaisesRegex(ValueError, "contiguous"):
                export_videos(episode, frames, "FAILED")


if __name__ == "__main__":
    unittest.main()
