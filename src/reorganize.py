"""Reorganize the flat leaf dataset into a per-plant tree.

The raw dataset stores every class in a single flat folder, with the
plant encoded as a name prefix:

    images/Apple_healthy/...
    images/Grape_Esca/...

This script copies it into a per-plant layout that matches the project
subject, leaving the originals untouched:

    by_plant/Apple/Apple_healthy/...
    by_plant/Grape/Grape_Esca/...
"""

import shutil
import sys
from pathlib import Path

import click

DEFAULT_SRC = "../data/leaves/images"
DEFAULT_DST = "../data/leaves/by_plant"


def plant_of(class_name):
    """Return the plant prefix (text before the first underscore)."""
    return class_name.split("_", 1)[0]


def reorganize(src, dst):
    """Copy each class folder under src into dst/<plant>/<class>."""
    class_dirs = sorted(p for p in src.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"no class subdirectories found in {src}")

    for class_dir in class_dirs:
        plant = plant_of(class_dir.name)
        target = dst / plant / class_dir.name
        if target.exists():
            click.echo(f"skip (exists): {target}")
            continue
        shutil.copytree(class_dir, target)
        click.echo(f"copied: {class_dir}  ->  {target}")


@click.command(help=__doc__)
@click.argument(
    "src", default=DEFAULT_SRC,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.argument(
    "dst", default=DEFAULT_DST,
    type=click.Path(file_okay=False, path_type=Path),
)
def main(src, dst):
    try:
        reorganize(src, dst)
    except (ValueError, OSError) as err:
        raise click.ClickException(str(err))


if __name__ == "__main__":
    sys.exit(main())
