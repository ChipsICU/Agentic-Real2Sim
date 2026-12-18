"""Install model wheels into the chosen Isaac runtime's own model-site.

Source-built packages are supplied as wheels (kaolin, pytorch3d, nvdiffrast,
gsplat); this script never adds another virtual environment to sys.path.
It intentionally does not run an upstream all-backend requirements file.
"""
import argparse
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from object_builder.runtime import configuration, environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime", required=True)
    p.add_argument("--requirements", type=Path, required=True,
                   help="reviewed package lock or wheel requirements for this Python/CUDA version")
    p.add_argument("--wheelhouse", type=Path, help="optional wheel directory, disables package index")
    a = p.parse_args(); config = configuration(a.runtime)
    if not a.requirements.is_file():
        raise ValueError("requirements file missing")
    command = [config["launcher"], "-m", "pip", "install", "--target", config["model_site"],
               "--upgrade", "-r", str(a.requirements.resolve())]
    if a.wheelhouse:
        command += ["--no-index", "--find-links", str(a.wheelhouse.resolve())]
    subprocess.run(command, env=environment(), check=True)


if __name__ == "__main__":
    main()
