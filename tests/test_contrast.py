"""Standalone demo of contrast augmentation.

This is a throwaway test script (not part of the graded turn-in) used
to eyeball the contrast augmentation in isolation before wiring it into
Augmentation.py.

Contrast is a photometric change: each pixel is pushed away from (or
pulled toward) a pivot value. Pivoting around the image mean keeps the
overall brightness roughly constant:

    out = (img - pivot) * factor + pivot

factor > 1 increases contrast, factor < 1 flattens it. --seed lets you
sample a random factor around the given one for dataset variety.

Usage:
    python tests/test_contrast.py [IMAGE] [--factor 1.5] [--pivot mean]
                                  [--seed 42] [--save OUTDIR] [--no-show]
"""

import sys
from pathlib import Path

import click
import cv2
import numpy as np
import matplotlib.pyplot as plt

DEFAULT_IMAGE = "data/leaves/by_plant/Apple/Apple_healthy/image (1000).JPG"


def contrast(img, factor, pivot="mean"):
    """Scale pixel deviations from a pivot by factor.

    pivot is "mean" (per-image mean, preserves brightness), "mid"
    (128, neutral gray) or "zero" (black, also brightens). Computation
    is done in float and clipped back to the 0-255 uint8 range.
    """
    if pivot == "mean":
        center = img.mean()
    elif pivot == "mid":
        center = 128.0
    elif pivot == "zero":
        center = 0.0
    else:
        raise ValueError("pivot must be 'mean', 'mid' or 'zero'")

    out = (img.astype(np.float32) - center) * factor + center
    return np.clip(out, 0, 255).astype(np.uint8)


def show(original_bgr, adjusted_bgr):
    """Display original and adjusted side by side (RGB for matplotlib)."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 5))
    ax_a.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    ax_a.set_title("Original")
    ax_a.axis("off")
    ax_b.imshow(cv2.cvtColor(adjusted_bgr, cv2.COLOR_BGR2RGB))
    ax_b.set_title("Contrast")
    ax_b.axis("off")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


@click.command(help=__doc__)
@click.argument(
    "image", default=DEFAULT_IMAGE,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--factor", default=1.5, show_default=True,
    help="contrast gain; >1 boosts, <1 flattens.",
)
@click.option(
    "--pivot", default="mean", show_default=True,
    type=click.Choice(["mean", "mid", "zero"]),
    help="value pixels are pushed away from.",
)
@click.option(
    "--seed", default=None, type=int,
    help="sample factor in [1, factor] for variety (default: exact).",
)
@click.option(
    "--save", "save_dir", default=None,
    type=click.Path(file_okay=False, path_type=Path), metavar="OUTDIR",
    help="save the adjusted image into OUTDIR.",
)
@click.option(
    "--no-show", is_flag=True,
    help="do not open an interactive window.",
)
def main(image, factor, pivot, seed, save_dir, no_show):
    img = cv2.imread(str(image))
    if img is None:
        raise click.ClickException(f"could not read image: {image}")

    if seed is not None:
        rng = np.random.default_rng(seed)
        factor = float(rng.uniform(min(1.0, factor), max(1.0, factor)))

    try:
        adjusted = contrast(img, factor, pivot=pivot)
    except ValueError as err:
        raise click.ClickException(str(err))

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / f"{image.stem}_Contrast{image.suffix}"
        cv2.imwrite(str(out), adjusted)
        click.echo(f"saved: {out}")

    if not no_show:
        show(img, adjusted)


if __name__ == "__main__":
    sys.exit(main())
