"""Append real/replay data to a source ZIP, preserving the repository layout."""
from pathlib import Path
import sys
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    paths = []
    for name in ("data/real", "data/replays"):
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        paths.append(directory)
        paths.extend(sorted(directory.rglob("*")))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Data symlinks require explicit handling before packaging")
    if any(not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError("Only regular files and directories can be packaged")

    snapshots = {path: (path.stat().st_size, path.stat().st_mtime_ns)
                 for path in paths if path.is_file()}
    total = sum(size for size, _ in snapshots.values())
    print(f"Adding {len(snapshots)} data files ({total / 1024**3:.2f} GiB)", flush=True)
    with zipfile.ZipFile(sys.argv[1], "a", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=3, allowZip64=True) as archive:
        existing = set(archive.namelist())
        for path in paths:
            name = "Agentic-Real2Sim/" + path.relative_to(root).as_posix()
            entry = name + "/" if path.is_dir() else name
            if entry in existing:
                raise ValueError(f"Duplicate archive entry: {entry}")
            if path.is_file() and snapshots[path][0] >= 512 * 1024**2:
                print(f"Compressing {path.relative_to(root)}", flush=True)
            archive.write(path, name)
        for path, expected in snapshots.items():
            current = path.stat()
            if (current.st_size, current.st_mtime_ns) != expected:
                raise RuntimeError(f"Data changed during packaging: {path}")
    print("Real and replay data added.", flush=True)


if __name__ == "__main__":
    main()
