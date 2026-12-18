"""Replay every frame through first entry; check RGB against robot silhouettes.

Unlike sparse pose tests, the full empty-background history is retained before
entry. RGB is compared with a long-render reference on the actual robot mask.
"""

import argparse
from pathlib import Path
from envs.peg_insertion.paths import PACKAGE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument(
        "--output", type=Path, default=PACKAGE / "data/validation/peg_insertion/render_stability"
    )
    parser.add_argument("--end", type=int, default=220)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(PACKAGE):
        parser.error("Output must be in this package")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "multi_gpu": False,
            "width": 1280,
            "height": 720,
            "extra_args": ["--/app/asyncRendering=false", "--/rtx/post/aa/op=4"],
        }
    )
    try:
        from envs.peg_insertion.expert.render_episode import render

        render(app, args.episode.resolve(), args.output.resolve(), 0, args.end, True)
    finally:
        app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__ == "__main__":
    main()
