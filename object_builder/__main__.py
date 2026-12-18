"""Supports both python -m object_builder and python /path/to/object_builder."""
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from object_builder.cli import main

main()
