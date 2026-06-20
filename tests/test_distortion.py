"""Standalone demo of perspective ("projective") distortion.

This is a throwaway test script (not part of the graded turn-in) used
to eyeball the distortion augmentation in isolation before wiring it
into Augmentation.py.

It nudges the four image corners by a random jitter and warps the image
to the new corners with a perspective transform. The jitter magnitude
is the single knob; --seed makes the result reproducible.

Usage:
    python tests/test_distortion.py [IMAGE] [--jitter 0.12] [--seed 42]
                                    [--save OUTDIR] [--no-show]
"""

import sys
from pathlib import Path

import click
import cv2
import numpy as np
import matplotlib.pyplot as plt

DEFAULT_IMAGE = "data/leaves/by_plant/Apple/Apple_healthy/image (1000).JPG"


def perspective_distort(img, jitter, rng):
    """Warp the image by jittering its four corners.

    jitter is expressed as a fraction of width/height (e.g. 0.12 means
    each corner may move up to 12% of the image size). rng is a numpy
    Generator so the caller controls reproducibility.
    """
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])

    max_dx, max_dy = jitter * w, jitter * h
    offsets = rng.uniform(
        low=[-max_dx, -max_dy], high=[max_dx, max_dy], size=(4, 2)
    )
    dst = np.float32(src + offsets)

    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        img, matrix, (w, h),
        borderMode=cv2.BORDER_REFLECT_101,
    )


def show(original_bgr, distorted_bgr):
    """Display original and distorted side by side (RGB for matplotlib)."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 5))
    ax_a.imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    ax_a.set_title("Original")
    ax_a.axis("off")
    ax_b.imshow(cv2.cvtColor(distorted_bgr, cv2.COLOR_BGR2RGB))
    ax_b.set_title("Distortion")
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
    "--jitter", default=0.12, show_default=True,
    help="max corner displacement as a fraction of image size.",
)
@click.option(
    "--seed", default=None, type=int,
    help="seed for reproducible distortion (default: random).",
)
@click.option(
    "--save", "save_dir", default=None,
    type=click.Path(file_okay=False, path_type=Path), metavar="OUTDIR",
    help="save the distorted image into OUTDIR.",
)
@click.option(
    "--no-show", is_flag=True,
    help="do not open an interactive window.",
)
def main(image, jitter, seed, save_dir, no_show):
    img = cv2.imread(str(image))
    if img is None:
        raise click.ClickException(f"could not read image: {image}")

    rng = np.random.default_rng(seed)
    distorted = perspective_distort(img, jitter, rng)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / f"{image.stem}_Distortion{image.suffix}"
        cv2.imwrite(str(out), distorted)
        click.echo(f"saved: {out}")

    if not no_show:
        show(img, distorted)


if __name__ == "__main__":
    sys.exit(main())
