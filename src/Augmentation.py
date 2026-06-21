import sys
import random
from pathlib import Path

import cv2
import numpy as np
import click
import matplotlib.pyplot as plt

# cv2.flip codes: >0 horizontal, 0 vertical, <0 both axes.
FLIP_CODES = {"horizontal": 1, "vertical": 0, "both": -1}


class ParameterSampler():
    def __init__(self,
                 param_name,
                 mean=None,
                 std=None,
                 u_min=0.0,
                 u_max=1.0,
                 distribution="uniform"):
        
        SUPPORTED_DISTRIBUTIONS = ["deterministic", "uniform", "normal"]
        if distribution  not in SUPPORTED_DISTRIBUTIONS:
            raise ValueError(f"Supported distributions: {SUPPORTED_DISTRIBUTIONS}")


        self.param_name = param_name
        self.mean = mean
        self.std = std

        self.u_min = u_min
        self.u_max = u_max

        self.distribution = distribution
    

    def to_deterministic(self) -> float:
        return self.mean

    def sample(self) -> float:
        if self.distribution == "deterministic":
            return self.to_deterministic()
        
        if self.distribution == "normal":
            return self.std * np.random.randn() + self.mean
        
        return np.random.uniform(low=self.u_min, high=self.u_max)

    def __str__(self):
        pass



class LeafImageAugmenter():
    def __init__(self,
                 rotate_sampler : ParameterSampler,
                 distortion_sampler : ParameterSampler,
                 crop_sampler: ParameterSampler,
                 contrast_sampler: ParameterSampler,
                 blur_sampler: ParameterSampler,
                 flip_horizontal=True,
                 flip_vertical=True,
                 ):

        samplers = {
            "rotate_sampler": rotate_sampler,
            "distortion_sampler": distortion_sampler,
            "crop_sampler": crop_sampler,
            "contrast_sampler": contrast_sampler,
            "blur_sampler": blur_sampler,
        }
        for name, sampler in samplers.items():
            if not isinstance(sampler, ParameterSampler):
                raise TypeError(
                    f"{name} must be a ParameterSampler, "
                    f"got {type(sampler).__name__}"
                )

        self.rotate_sampler = rotate_sampler
        self.distortion_sampler = distortion_sampler
        self.crop_sampler = crop_sampler
        self.contrast_sampler = contrast_sampler
        self.blur_sampler = blur_sampler

        self.flip_horizontal = flip_horizontal
        self.flip_vertical = flip_vertical
        
    
    # ===========Implementation of transformations=============
    def _flip(self, img):
        """Mirror the image along axis ('horizontal', 'vertical', 'both')."""
        
        if self.flip_horizontal and self.flip_vertical:
            flip_by_axis_choice = random.choice(["horizontal", "vertical", "both"])
            return cv2.flip(img, FLIP_CODES[flip_by_axis_choice])
        
        if self.flip_horizontal:
            return cv2.flip(img, FLIP_CODES["horizontal"])
        
        return cv2.flip(img, FLIP_CODES["vertical"])


    def _rotate(self, img):
        degree = self.rotate_sampler.sample()

        h, w = img.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degree, 1.0)
        return cv2.warpAffine(
            img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )


    def _crop(self, img):
        """Crop a sampled fraction at a random spot, resize back."""
        scale = self.crop_sampler.sample()

        h, w = img.shape[:2]
        crop_w, crop_h = int(w * scale), int(h * scale)
        x0 = int(np.random.randint(0, w - crop_w + 1))
        y0 = int(np.random.randint(0, h - crop_h + 1))

        cropped = img[y0:y0 + crop_h, x0:x0 + crop_w]
        return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


    def _distortion(self, img):
        """Warp the image by jittering its four corners (perspective)."""
        jitter = self.distortion_sampler.sample()

        h, w = img.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        max_dx, max_dy = jitter * w, jitter * h
        offsets = np.random.uniform(
            low=[-max_dx, -max_dy], high=[max_dx, max_dy], size=(4, 2)
        )
        dst = np.float32(src + offsets)

        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(
            img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101
        )


    def _contrast(self, img):
        """Scale pixel deviations from the image mean by a sampled factor."""
        factor = self.contrast_sampler.sample()

        center = img.mean()
        out = (img.astype(np.float32) - center) * factor + center
        return np.clip(out, 0, 255).astype(np.uint8)


    def _blur(self, img):
        """Apply a Gaussian blur with a sampled (odd) kernel size."""
        ksize = max(1, int(self.blur_sampler.sample()))
        if ksize % 2 == 0:
            ksize += 1

        return cv2.GaussianBlur(img, (ksize, ksize), 0)


def default_augmenter() -> "LeafImageAugmenter":
    """Build a LeafImageAugmenter with sensible default samplers."""
    return LeafImageAugmenter(
        rotate_sampler=ParameterSampler("rotate", u_min=-20, u_max=20),
        distortion_sampler=ParameterSampler(
            "distortion", u_min=0.08, u_max=0.15
        ),
        crop_sampler=ParameterSampler("crop", u_min=0.7, u_max=0.9),
        contrast_sampler=ParameterSampler("contrast", u_min=1.3, u_max=1.8),
        blur_sampler=ParameterSampler("blur", u_min=15, u_max=20),
        flip_horizontal=True,
        flip_vertical=True,
    )


def build_augmentations(image_path, augmenter=None):
    """Read an image and return (original, {label: augmented_image}).

    image_path is read with OpenCV; augmenter defaults to
    default_augmenter() when not supplied. Each augmentation is applied
    once so callers share the exact same (random) results.
    """
    if augmenter is None:
        augmenter = default_augmenter()

    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"could not read image: {image_path}")

    transforms = {
        "Flip": augmenter._flip,
        "Rotate": augmenter._rotate,
        "Blur": augmenter._blur,
        "Contrast": augmenter._contrast,
        "Crop": augmenter._crop,
        "Distortion": augmenter._distortion,
    }
    augmented = {label: fn(img) for label, fn in transforms.items()}
    return img, augmented


def _plot_row(original, augmented):
    """Plot the original and its augmentations in a single row."""
    panels = [("Original", original)] + list(augmented.items())

    fig, axes = plt.subplots(1, len(panels), figsize=(2.2 * len(panels), 2.8))
    for ax, (label, panel) in zip(axes, panels):
        ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        ax.set_title(label)
        ax.axis("off")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def show_augmentations_row(image_path, augmenter=None):
    """Display the original image and its 6 augmentations in one row."""
    original, augmented = build_augmentations(image_path, augmenter)
    _plot_row(original, augmented)


def save_augmentations(image_path, augmented, out_dir=None):
    """Save each augmentation as '<stem>_<Label><suffix>'.

    Files go next to the original image unless out_dir is given.
    """
    path = Path(image_path)
    out_dir = Path(out_dir) if out_dir is not None else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, panel in augmented.items():
        dest = out_dir / f"{path.stem}_{label}{path.suffix}"
        cv2.imwrite(str(dest), panel)
        click.echo(f"saved: {dest}")


@click.command()
@click.argument(
    "image",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--save", is_flag=True, default=False,
    help="save each augmentation to disk (off by default).",
)
@click.option(
    "--out", "out_dir", default=None,
    type=click.Path(file_okay=False, path_type=Path), metavar="OUTDIR",
    help="directory to save into (default: the image's own directory).",
)
@click.option(
    "--no-show", is_flag=True,
    help="do not open the augmentation window.",
)
def main(image, save, out_dir, no_show):
    """Show (and optionally save) the 6 augmentations of an image."""
    try:
        original, augmented = build_augmentations(image)
    except ValueError as err:
        raise click.ClickException(str(err))

    if save:
        save_augmentations(image, augmented, out_dir)

    if not no_show:
        _plot_row(original, augmented)


if __name__ == "__main__":
    sys.exit(main())
