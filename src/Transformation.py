import sys
import math
from pathlib import Path

import cv2
import numpy as np
import click
import matplotlib.pyplot as plt


class ImageTransformator():
    def __init__(self):
        pass

    def _canny_edge_detection(self, img, t1=200, t2=300):
        """Detect edges with Canny hysteresis thresholds.

        t1 (lower) and t2 (upper) gate edges by gradient strength:
        gradients above t2 are kept as strong edges, those below t1 are
        dropped, and those in between survive only if connected to a
        strong edge. Lower thresholds yield more (noisier) edges, higher
        ones keep only the boldest.
        """
        edges = cv2.Canny(img, threshold1=t1, threshold2=t2)
        return edges

    def _to_grayscale(self, img):
        """Convert a BGR image to single-channel grayscale (intensity)."""
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _orb(self, img, n_features=40):
        """Detect ORB keypoints on grayscale, draw them on the color image."""
        gray = self._to_grayscale(img)
        orb = cv2.ORB_create(nfeatures=n_features)
        keypoints = orb.detect(gray, None)
        return cv2.drawKeypoints(
            img, keypoints, None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

    def _shi_tomasi(self, img, max_corners=100,
                    quality_level=0.01, min_distance=10):
        """Detect Shi-Tomasi corners on grayscale, draw them on color.

        max_corners caps how many corners are returned, quality_level
        (0-1) is the minimum accepted corner score relative to the best
        one, and min_distance is the minimum pixel gap between corners.
        """
        gray = self._to_grayscale(img)
        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=max_corners,
            qualityLevel=quality_level, minDistance=min_distance,
        )
        out = img.copy()
        if corners is not None:
            for x, y in corners.reshape(-1, 2):
                cv2.circle(out, (int(x), int(y)), 3, (0, 255, 0), -1)
        return out

    def _binary_mask(self, img):
        """Return a cleaned binary leaf mask (255 = leaf) via LAB + Otsu.

        Uses LAB chroma distance from neutral gray: the background is
        near-neutral (a, b ~ 128) while both green leaf and brown/red
        lesions deviate, so diseased regions stay foreground. Otsu picks
        the threshold automatically; the mask is then cleaned with
        morphology and reduced to the largest blob.
        """
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
        a, b = lab[:, :, 1] - 128, lab[:, :, 2] - 128
        chroma = np.sqrt(a * a + b * b).clip(0, 255).astype(np.uint8)
        _, mask = cv2.threshold(
            chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
        return mask

    def _mask(self, img):
        """Composite the segmented leaf onto a white background."""
        mask = self._binary_mask(img)
        white = np.full_like(img, 255)
        return np.where(mask[:, :, None] == 255, img, white)

    def _roi_objects(self, img, alpha=0.2):
        """Highlight the leaf with a green tint inside a blue ROI rectangle.

        The leaf region is blended with green at the given alpha (0 = no
        tint, 1 = solid) so texture and lesions stay visible, and its
        contour is outlined for a crisp object boundary.
        """
        mask = self._binary_mask(img)
        green = np.full_like(img, (0, 255, 0))
        tinted = cv2.addWeighted(img, 1 - alpha, green, alpha, 0)
        out = np.where(mask[:, :, None] == 255, tinted, img)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, (0, 255, 0), 2)

        h, w = img.shape[:2]
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (255, 0, 0), 5)
        return out


# Registry: key -> (method name, display title, single-channel output?)
TRANSFORMATIONS = {
    "canny": ("_canny_edge_detection", "Canny edges", True),
    "grayscale": ("_to_grayscale", "Grayscale", True),
    "orb": ("_orb", "ORB keypoints", False),
    "shi_tomasi": ("_shi_tomasi", "Shi-Tomasi corners", False),
    "mask": ("_mask", "Leaf mask (Otsu)", False),
    "roi_objects": ("_roi_objects", "ROI objects", False),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _imshow(ax, image, title, is_gray):
    """Draw a BGR or single-channel image on an axis with a title."""
    if is_gray:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")


def _plot_one(img, transformed, title, is_gray):
    """Show the original next to a single transformation."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 5))
    _imshow(ax_a, img, "Original", False)
    _imshow(ax_b, transformed, title, is_gray)
    fig.tight_layout()
    return fig


def _plot_all(img, transformator):
    """Show the original plus every registered transformation in a grid."""
    panels = [(img, "Original", False)]
    for method_name, title, is_gray in TRANSFORMATIONS.values():
        panels.append((getattr(transformator, method_name)(img), title,
                       is_gray))

    cols = 4
    rows = math.ceil(len(panels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
    axes = axes.flatten()
    for ax, (image, title, is_gray) in zip(axes, panels):
        _imshow(ax, image, title, is_gray)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def save_transformations(src_dir, dst_dir, name=None):
    """Save transformations of every image in src_dir into dst_dir.

    With name=None all registered transformations are saved; otherwise
    only the named one. Output files are '<stem>_<key><suffix>'.
    """
    if name is not None:
        items = [(name, *TRANSFORMATIONS[name])]
    else:
        items = [(key, *value) for key, value in TRANSFORMATIONS.items()]

    images = sorted(
        f for f in Path(src_dir).iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise click.ClickException(f"no images found in {src_dir}")

    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    transformator = ImageTransformator()

    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        for key, method_name, _title, _is_gray in items:
            out = getattr(transformator, method_name)(img)
            cv2.imwrite(str(dst_dir / f"{path.stem}_{key}{path.suffix}"), out)

    click.echo(f"saved {len(images)} image(s) of transformations to {dst_dir}")


@click.command()
@click.argument(
    "image", required=False,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--src", "src_dir", default=None,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="source directory of images (save mode).",
)
@click.option(
    "--dst", "dst_dir", default=None,
    type=click.Path(file_okay=False, path_type=Path),
    help="destination directory for saved transformations (save mode).",
)
@click.option(
    "--transformation", "-t", "name",
    type=click.Choice(list(TRANSFORMATIONS)), default=None,
    help="restrict to one transformation (default: all in save mode, "
         "orb in display mode).",
)
@click.option(
    "--all", "-a", "show_all", is_flag=True,
    help="display mode: show the original and all 6 in a grid.",
)
@click.option(
    "--no-show", is_flag=True,
    help="display mode: do not open the transformation window.",
)
def main(image, src_dir, dst_dir, name, show_all, no_show):
    """Display an image's transformations, or save a directory's.

    Pass an IMAGE to display, or --src/--dst to batch-save.
    """
    if src_dir is not None or dst_dir is not None:
        if src_dir is None or dst_dir is None:
            raise click.ClickException("save mode requires --src and --dst")
        save_transformations(src_dir, dst_dir, name)
        return

    if image is None:
        raise click.ClickException(
            "provide an IMAGE to display, or --src and --dst to save"
        )

    img = cv2.imread(str(image))
    if img is None:
        raise click.ClickException(f"could not read image: {image}")

    transformator = ImageTransformator()
    if show_all:
        fig = _plot_all(img, transformator)
    else:
        method_name, title, is_gray = TRANSFORMATIONS[name or "orb"]
        transformed = getattr(transformator, method_name)(img)
        fig = _plot_one(img, transformed, title, is_gray)

    if not no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
