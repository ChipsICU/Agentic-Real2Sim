"""Install a verified Object Builder delivery into assets/tasks/<asset_id>."""
import argparse
from pathlib import Path
from envs.common.config import REPO
from envs.common.asset_package import install_builder_asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--asset-id', required=True)
    parser.add_argument('--source-label', required=True, help='Portable run name or provenance label')
    args = parser.parse_args()
    destination = REPO / 'assets/tasks' / args.asset_id
    if destination.parent.resolve() != (REPO / 'assets/tasks').resolve():
        parser.error('asset-id must name an immediate child of assets/tasks')
    try:
        print(install_builder_asset(args.bundle, destination, args.asset_id, args.source_label))
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc) + '\n')


if __name__ == '__main__':
    main()
