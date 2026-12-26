"""
Medical AI Project
Week 02 - Reusable Image Preprocessing Module

Dataset: IU X-Ray

Provides configuration-driven image preprocessing
with anatomical orientation preservation.
"""

import json

from pathlib import Path

import numpy as np

from PIL import Image


# Resolve configuration path independently of working directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "preprocessing_config.json"
)


def load_config():

    """Load and validate preprocessing configuration."""

    if not CONFIG_PATH.is_file():

        raise FileNotFoundError(
            f"Configuration not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    required_sections = {

        "config_version",
        "dataset",
        "input",
        "resize",
        "padding",
        "normalization",
        "orientation",
        "augmentation",
        "pipeline_modes",
        "reproducibility",
        "output"

    }

    if not isinstance(config, dict):

        raise ValueError("Invalid configuration structure.")

    missing = required_sections - set(config)

    if missing:

        raise ValueError(
            f"Missing configuration sections: {sorted(missing)}"
        )

    resize = config["resize"]

    resolutions = resize["supported_resolutions"]

    if not isinstance(resolutions, list) or not resolutions:

        raise ValueError("Invalid resolution list.")

    if not all(
        type(size) is int and size > 0
        for size in resolutions
    ):

        raise ValueError("Invalid target resolution.")

    if resize["default_resolution"] not in resolutions:

        raise ValueError(
            "Default resolution is not supported."
        )

    if resize["resampling_method"] != "LANCZOS":

        raise ValueError("Unsupported resampling method.")

    if (
        not resize["preserve_aspect_ratio"]
        or resize["allow_cropping"]
        or resize["allow_stretching"]
    ):

        raise ValueError("Invalid resize policy.")

    padding = config["padding"]

    if (
        not padding["enabled"]
        or padding["value"] != 0
        or padding["position"] != "center"
        or padding["method"] != "constant"
    ):

        raise ValueError("Invalid padding configuration.")

    normalization = config["normalization"]

    if (
        not normalization["enabled"]
        or normalization["factor"] != 255.0
        or normalization["output_dtype"] != "float32"
    ):

        raise ValueError("Invalid normalization configuration.")

    orientation = config["orientation"]

    if not orientation["preserve_original"]:

        raise ValueError("Original orientation must be preserved.")

    for key in (
        "horizontal_flip",
        "vertical_flip",
        "rotation",
        "geometric_distortion"
    ):

        if orientation[key]:

            raise ValueError(
                f"Unsupported geometric transformation: {key}"
            )

    augmentation = config["augmentation"]

    if augmentation["enabled_by_default"]:

        raise ValueError(
            "Baseline augmentation must be disabled."
        )

    if not augmentation["training_only"]:

        raise ValueError("Augmentation must be training-only.")

    if augmentation["allowed_transforms"] != ["gamma"]:

        raise ValueError("Only gamma augmentation is supported.")

    if (
        augmentation["brightness_enabled"]
        or augmentation["contrast_enabled"]
    ):

        raise ValueError(
            "Brightness and contrast must remain disabled."
        )

    factors = augmentation["gamma_factors"]

    if not factors or not all(
        factor in (0.95, 1.05)
        for factor in factors
    ):

        raise ValueError("Unsupported gamma factors.")

    for mode in ("validation", "test", "inference"):

        if config["pipeline_modes"][mode]["allow_augmentation"]:

            raise ValueError(
                f"Augmentation is not permitted in {mode}."
            )

    return config


# Load configuration once during module import

CONFIG = load_config()

PADDING_VALUE = CONFIG["padding"]["value"]

NORMALIZATION_FACTOR = CONFIG["normalization"]["factor"]

DEFAULT_RESOLUTION = CONFIG["resize"]["default_resolution"]

SUPPORTED_RESOLUTIONS = tuple(
    CONFIG["resize"]["supported_resolutions"]
)

SEED = CONFIG["reproducibility"]["random_seed"]


def resize_with_padding(image, target_size):

    # Validate input
    if image.mode != "L":
        raise ValueError("Expected a grayscale image.")

    if target_size <= 0:
        raise ValueError("Target size must be positive.")

    # Original image dimensions
    original_width, original_height = image.size

    # Calculate scaling factor
    scale = min(
        target_size / original_width,
        target_size / original_height
    )

    # Calculate new dimensions
    new_width = max(1, round(original_width * scale))

    new_height = max(1, round(original_height * scale))

    # Resize without stretching
    resized_image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create black canvas
    padded_image = Image.new(
        "L",
        (target_size, target_size),
        color=PADDING_VALUE
    )

    # Calculate center position
    left = (target_size - new_width) // 2

    top = (target_size - new_height) // 2

    # Place resized image at the center
    padded_image.paste(
        resized_image,
        (left, top)
    )

    return padded_image


def normalize_image(image):

    # Convert image to NumPy array
    image_array = np.asarray(image)

    # Validate image data type
    if image_array.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")

    # Validate grayscale image
    if image_array.ndim != 2:
        raise ValueError("Expected grayscale image.")

    # Convert into float32
    image_array = image_array.astype(np.float32)

    # Normalize pixel values
    normalized_image = (
        image_array / NORMALIZATION_FACTOR
    )

    return normalized_image


def create_content_mask(original_size, target_size):

    # Original image dimensions
    width, height = original_size

    # Calculate scaling factor
    scale = min(
        target_size / width,
        target_size / height
    )

    # Calculate actual content dimensions
    new_width = max(1, round(width * scale))

    new_height = max(1, round(height * scale))

    # Calculate padding position
    left = (target_size - new_width) // 2

    top = (target_size - new_height) // 2

    # Create boolean mask
    mask = np.zeros(
        (target_size, target_size),
        dtype=bool
    )

    # Mark original image region
    mask[
        top:top + new_height,
        left:left + new_width
    ] = True

    return mask


def extract_image_content(image, mask):

    # Validate dimensions
    if image.shape != mask.shape:
        raise ValueError(
            "Image and mask dimensions do not match."
        )

    # Find valid image coordinates
    rows, cols = np.where(mask)

    if len(rows) == 0:
        raise ValueError("Empty content mask.")

    # Determine content boundaries
    top = rows.min()
    bottom = rows.max() + 1

    left = cols.min()
    right = cols.max() + 1

    # Validate rectangular content mask
    if not mask[top:bottom, left:right].all():
        raise ValueError("Expected rectangular mask.")

    # Extract original content region
    content = image[
        top:bottom,
        left:right
    ]

    return content


def apply_intensity_transform(
    image,
    mask,
    transform_type,
    factor
):

    # Validate input
    if image.dtype != np.float32:
        raise ValueError("Expected float32 image.")

    if image.shape != mask.shape:
        raise ValueError("Image and mask shape mismatch.")

    if not np.isfinite(image).all():
        raise ValueError("Invalid pixel values.")

    if image.min() < 0 or image.max() > 1:
        raise ValueError("Expected normalized image.")

    if not mask.any():
        raise ValueError("Empty content mask.")

    # Preserve original image
    output = image.copy()

    # Select actual image content
    pixels = image[mask]

    # Original baseline
    if transform_type == "original":

        transformed = pixels.copy()

    # Brightness adjustment
    elif transform_type == "brightness":

        transformed = pixels * factor

    # Contrast adjustment
    elif transform_type == "contrast":

        mean_intensity = pixels.mean()

        transformed = (
            (pixels - mean_intensity)
            * factor
            + mean_intensity
        )

    # Gamma correction
    elif transform_type == "gamma":

        transformed = np.power(
            pixels,
            factor
        )

    else:

        raise ValueError(
            "Unsupported transformation."
        )

    # Calculate clipping before restricting range
    clipping_percentage = float(
        np.mean(
            (transformed < 0)
            | (transformed > 1)
        ) * 100
    )

    # Restrict pixel values to [0, 1]
    transformed = np.clip(
        transformed,
        0.0,
        1.0
    )

    # Update only actual image content
    output[mask] = transformed

    return output.astype(np.float32), clipping_percentage


def load_image(
    image_path,
    resolution=None,
    mode="inference",
    augment=False,
    seed=None
):

    """
    Load and preprocess a grayscale chest X-ray.

    Parameters
    ----------
    image_path : str or Path
        Path to the original PNG image.

    resolution : int or None
        Supported target resolution.

    mode : str
        train, validation, test, or inference.

    augment : bool
        Enable optional training-only gamma augmentation.

    seed : int or None
        Random seed for reproducible augmentation.

    Returns
    -------
    dict
        Processed image, content mask, and metadata.
    """

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    valid_modes = (
        "train",
        "validation",
        "test",
        "inference"
    )

    if mode not in valid_modes:

        raise ValueError(
            f"Unsupported pipeline mode: {mode}"
        )

    if resolution is None:

        resolution = DEFAULT_RESOLUTION

    if (
        type(resolution) is not int
        or resolution not in SUPPORTED_RESOLUTIONS
    ):

        raise ValueError(
            f"Unsupported resolution: {resolution}"
        )

    if type(augment) is not bool:

        raise TypeError("augment must be a boolean.")

    if augment and (
        mode != "train"
        or not CONFIG["pipeline_modes"][mode]["allow_augmentation"]
    ):

        raise ValueError(
            "Augmentation is permitted only during training."
        )

    if seed is None:

        seed = SEED

    if type(seed) is not int or seed < 0:

        raise ValueError(
            "Seed must be a non-negative integer."
        )

    # Load original image without modifying the source file

    with Image.open(image_path) as image:

        image.load()

        if image.format != "PNG":

            raise ValueError("Expected a PNG image.")

        if image.mode != "L":

            raise ValueError(
                "Expected an 8-bit grayscale image."
            )

        original_size = image.size

        resized_image = resize_with_padding(
            image,
            resolution
        )

    # Normalize image

    processed_image = normalize_image(
        resized_image
    )

    # Generate content mask

    content_mask = create_content_mask(
        original_size,
        resolution
    )

    # Default baseline

    transformation = "original"

    factor = 1.0

    clipping_percentage = 0.0

    # Apply optional gamma augmentation

    if augment:

        rng = np.random.default_rng(seed)

        factor = float(

            rng.choice(
                CONFIG["augmentation"]["gamma_factors"]
            )

        )

        transformation = "gamma"

        processed_image, clipping_percentage = (
            apply_intensity_transform(
                processed_image,
                content_mask,
                transformation,
                factor
            )
        )

    # Validate final output

    expected_shape = (
        resolution,
        resolution
    )

    if processed_image.shape != expected_shape:

        raise ValueError("Unexpected output shape.")

    if content_mask.shape != expected_shape:

        raise ValueError("Unexpected content mask shape.")

    if content_mask.dtype != np.bool_:

        raise TypeError("Content mask must be boolean.")

    if not content_mask.any():

        raise ValueError("Empty image content region.")

    if processed_image.dtype != np.float32:

        raise TypeError("Expected float32 output.")

    if not np.isfinite(processed_image).all():

        raise ValueError("Non-finite output values.")

    if (
        processed_image.min() < 0.0
        or processed_image.max() > 1.0
    ):

        raise ValueError("Output outside [0, 1].")

    if not np.all(
        processed_image[~content_mask] == 0.0
    ):

        raise ValueError("Padding preservation failed.")

    padding_percentage = float(
        (1.0 - content_mask.mean()) * 100
    )

    # Return image and preprocessing information

    return {

        "image": processed_image,

        "content_mask": content_mask,

        "original_size": original_size,

        "resolution": resolution,

        "mode": mode,

        "augmentation_applied": augment,

        "transformation": transformation,

        "factor": factor,

        "seed": seed,

        "clipping_percentage": clipping_percentage,

        "padding_percentage": padding_percentage

    }
