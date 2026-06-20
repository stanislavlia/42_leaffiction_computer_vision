"""Standalone demo of crop augmentation.

This is a throwaway test script (not part of the graded turn-in) used
to eyeball the crop augmentation in isolation before wiring it into
Augmentation.py.

It keeps a sub-window of the image whose size is `scale` times the
original (e.g. scale=0.8 keeps 80% of width/height), placed at a random
position, then resizes it back to the original dimensions so every
augmented image keeps a uniform size. --seed makes it reproducible;
--center forces a centered crop instead of a random one.

Usage:
    python tests/test_crop.py [IMAGE] [--scale 0.8] [--seed 42]
                              [--center] [--no-resize]
                              [--save OUTDIR] [--no-show]
"""

import sys
from pathlib import Path

import click
import cv2
import numpy as np
import matplotlib.pyplot as plt

DEFAULT_IMAGE = "data/leaves/by_plant/Apple/Apple_healthy/image (1000).JPG"


def crop(img, scale, rng, center=False, resize_back=True):
    """Crop a `scale` fraction of the image and optionally resize back.

    scale is the kept fraction of width/height (0 < scale <= 1). When
    center is False the crop origin is drawn from rng; otherwise the
    crop is centered. rng is a numpy Generator for reproducibility.
    """
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")

    h, w = img.shape[:2]
    crop_w, crop_h = int(w * scale), int(h * scale)

    if center:
        x0, y0 = (w - crop_w) // 2, (h - crop_h) // 2
    else:
        x0 = int(rng.integers(0, w - crop_w + 1))
        y0 = int(rng.integers(0, h - crop_h + 1))

    cropped = img[y0:y0 + crop_h, x0:x0 + crop_w]
    if resize_back:
        cropped = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return cropped


def show(original_bgr, cropped_bgr):
    """Display original and cropped side by side (RGB for matplotlib)."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 5))
    ax_a.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    ax_a.set_title("Original")
    ax_a.axis("off")
    ax_b.imshow(cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB))
    ax_b.set_title("Crop")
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
    "--scale", default=0.8, show_default=True,
    help="kept fraction of width/height (0 < scale <= 1).",
)
@click.option(
    "--seed", default=None, type=int,
    help="seed for a reproducible random crop (default: random).",
)
@click.option(
    "--center", is_flag=True,
    help="center the crop instead of placing it randomly.",
)
@click.option(
    "--no-resize", is_flag=True,
    help="keep the cropped size instead of resizing back to original.",
)
@click.option(
    "--save", "save_dir", default=None,
    type=click.Path(file_okay=False, path_type=Path), metavar="OUTDIR",
    help="save the cropped image into OUTDIR.",
)
@click.option(
    "--no-show", is_flag=True,
    help="do not open an interactive window.",
)
def main(image, scale, seed, center, no_resize, save_dir, no_show):
    img = cv2.imread(str(image))
    if img is None:
        raise click.ClickException(f"could not read image: {image}")

    rng = np.random.default_rng(seed)
    try:
        cropped = crop(
            img, scale, rng, center=center, resize_back=not no_resize
        )
    except ValueError as err:
        raise click.ClickException(str(err))

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / f"{image.stem}_Crop{image.suffix}"
        cv2.imwrite(str(out), cropped)
        click.echo(f"saved: {out}")

    if not no_show:
        show(img, cropped)


if __name__ == "__main__":
    sys.exit(main())
