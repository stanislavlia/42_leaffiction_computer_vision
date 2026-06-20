"""Analyse a plant dataset directory and chart its class distribution.

Given a directory whose immediate subdirectories are image classes
(e.g. ``Apple/Apple_healthy``, ``Apple/Apple_scab``), count the images
in each class and render a pie chart and a bar chart of the
distribution. The plant name is taken from the given directory.

Usage:
    Distribution.py <directory> [--save [OUTDIR]] [--no-show]
"""

import sys
from pathlib import Path

import click
import matplotlib.pyplot as plt

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Bright green reserved for the healthy class so it always stands out.
HEALTHY_COLOR = (0.20, 0.80, 0.25)
# Distinct, non-green colors cycled across the remaining classes.
OTHER_COLORS = (
    (0.20, 0.45, 0.85),   # blue
    (0.90, 0.45, 0.15),   # orange
    (0.75, 0.20, 0.55),   # magenta
    (0.55, 0.35, 0.75),   # purple
    (0.60, 0.40, 0.25),   # brown
    (0.30, 0.70, 0.80),   # teal
)


def assign_colors(labels):
    """Map labels to colors, forcing any healthy class to bright green."""
    colors = []
    i = 0
    for label in labels:
        if "healthy" in label.lower():
            colors.append(HEALTHY_COLOR)
        else:
            colors.append(OTHER_COLORS[i % len(OTHER_COLORS)])
            i += 1
    return colors


def count_images(directory):
    """Return {class_name: image_count} for each subdirectory.

    Only immediate subdirectories are treated as classes, and only
    files with an image extension are counted.
    """
    counts = {}
    for entry in sorted(directory.iterdir()):
        if not entry.is_dir():
            continue
        n = sum(
            1 for f in entry.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES
        )
        if n:
            counts[entry.name] = n
    return counts


def build_figure(plant, counts):
    """Build a figure holding the pie chart and the bar chart."""
    labels = list(counts.keys())
    values = list(counts.values())
    colors = assign_colors(labels)

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{plant} class distribution")

    ax_pie.pie(
        values, labels=labels, autopct="%1.1f%%",
        colors=colors, startangle=90,
    )
    ax_pie.axis("equal")

    ax_bar.bar(labels, values, color=colors)
    ax_bar.set_ylabel("number of images")
    ax_bar.tick_params(axis="x", rotation=30)
    for label in ax_bar.get_xticklabels():
        label.set_horizontalalignment("right")

    fig.tight_layout()
    return fig


@click.command(help=__doc__)
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--save", "save_dir", is_flag=False, flag_value=".", default=None,
    type=click.Path(file_okay=False, path_type=Path), metavar="OUTDIR",
    help="save the chart as a PNG into OUTDIR (default: current dir).",
)
@click.option(
    "--no-show", is_flag=True,
    help="do not open an interactive window.",
)
def main(directory, save_dir, no_show):
    counts = count_images(directory)
    if not counts:
        raise click.ClickException(f"no images found under {directory}")

    plant = directory.resolve().name
    fig = build_figure(plant, counts)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / f"{plant}_distribution.png"
        fig.savefig(out, dpi=120)
        click.echo(f"saved: {out}")

    if not no_show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
