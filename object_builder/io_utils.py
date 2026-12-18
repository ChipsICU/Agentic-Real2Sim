"""Portable, deterministic artifact I/O."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("artifact path must remain inside bundle")
    return path


def manifest(root):
    root = Path(root)
    files = {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.name != "manifest.json"}
    write(root / "manifest.json", {"schema_version": "1.0", "files": files})


def verify(root):
    root = Path(root)
    files = read(root / "manifest.json")["files"]
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"}
    if actual != set(files):
        raise ValueError("bundle file inventory changed")
    for name, expected in files.items():
        if digest(inside(root, name)) != expected:
            raise ValueError("bundle hash mismatch: " + name)

