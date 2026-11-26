"""
Unit tests for AI-VISTA Step 5B: Image Disturbance Utilities.

Verifies:
  1. Shape/dtype preservation across all disturbance functions.
  2. Output actually differs from input where a real perturbation is expected.
  3. Pixel values remain within valid [0, 255] range.
  4. Gaussian noise is reproducible given a fixed seed.
  5. Disturbance functions accept ONLY image + scalar parameters
     (no world/camera/ground-truth access is possible by construction).
"""

import inspect
import sys
from pathlib import Path

import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.disturbances.image_disturbances import (
    add_gaussian_noise,
    adjust_brightness,
    adjust_contrast,
    apply_gaussian_blur,
)


def _sample_image() -> np.ndarray:
    """Deterministic flat-gray test image with a bright synthetic spot."""
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    img[235:246, 315:326] = 255
    return img


def test_gaussian_noise_shape_dtype_and_range():
    image = _sample_image()
    noisy = add_gaussian_noise(image, sigma=15.0, seed=42)

    assert noisy.shape == image.shape
    assert noisy.dtype == image.dtype
    assert noisy.min() >= 0 and noisy.max() <= 255
    assert not np.array_equal(noisy, image)


def test_gaussian_noise_reproducible_with_seed():
    image = _sample_image()
    noisy_a = add_gaussian_noise(image, sigma=15.0, seed=42)
    noisy_b = add_gaussian_noise(image, sigma=15.0, seed=42)
    noisy_c = add_gaussian_noise(image, sigma=15.0, seed=43)

    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a, noisy_c)


def test_gaussian_noise_levels_pinned_values():
    image = _sample_image()
    low = add_gaussian_noise(image, sigma=5.0, seed=42)
    medium = add_gaussian_noise(image, sigma=15.0, seed=43)
    high = add_gaussian_noise(image, sigma=30.0, seed=44)

    # Higher sigma should generally produce larger mean absolute deviation.
    dev_low = np.mean(np.abs(low.astype(np.float32) - image.astype(np.float32)))
    dev_medium = np.mean(np.abs(medium.astype(np.float32) - image.astype(np.float32)))
    dev_high = np.mean(np.abs(high.astype(np.float32) - image.astype(np.float32)))

    assert dev_low < dev_medium < dev_high


def test_brightness_dimmer_and_brighter():
    image = _sample_image()
    dimmer = adjust_brightness(image, delta=-50.0)
    brighter = adjust_brightness(image, delta=50.0)

    assert dimmer.shape == image.shape and dimmer.dtype == image.dtype
    assert brighter.shape == image.shape and brighter.dtype == image.dtype
    assert dimmer.min() >= 0 and dimmer.max() <= 255
    assert brighter.min() >= 0 and brighter.max() <= 255

    # Flat background region should be strictly darker / brighter than original.
    assert dimmer[0, 0, 0] < image[0, 0, 0]
    assert brighter[0, 0, 0] > image[0, 0, 0]


def test_contrast_reduced_and_increased():
    image = _sample_image()
    reduced = adjust_contrast(image, factor=0.6)
    increased = adjust_contrast(image, factor=1.4)

    assert reduced.shape == image.shape and reduced.dtype == image.dtype
    assert increased.shape == image.shape and increased.dtype == image.dtype
    assert reduced.min() >= 0 and reduced.max() <= 255
    assert increased.min() >= 0 and increased.max() <= 255

    # Reducing contrast should pull the bright spot toward mid-gray (lower peak value).
    assert reduced[240, 320, 0] < image[240, 320, 0]
    # Increasing contrast should push the bright spot further from mid-gray (or saturate).
    assert increased[240, 320, 0] >= image[240, 320, 0]


def test_gaussian_blur_shape_dtype_and_smoothing():
    image = _sample_image()
    blurred = apply_gaussian_blur(image, ksize=5, sigma=1.5)

    assert blurred.shape == image.shape
    assert blurred.dtype == image.dtype
    assert not np.array_equal(blurred, image)

    # Blur should reduce the sharp peak intensity of the synthetic spot's edge.
    assert int(blurred[235, 320, 0]) <= int(image[235, 320, 0])


def test_gaussian_blur_even_ksize_is_made_odd():
    image = _sample_image()
    # Should not raise, and should behave equivalently to the nearest odd kernel.
    blurred_even = apply_gaussian_blur(image, ksize=4, sigma=1.5)
    blurred_odd = apply_gaussian_blur(image, ksize=5, sigma=1.5)

    assert blurred_even.shape == image.shape
    assert np.array_equal(blurred_even, blurred_odd)


def test_disturbance_functions_have_no_ground_truth_parameters():
    """
    Architectural contract: disturbance functions must only ever accept an
    image plus scalar disturbance parameters -- never world/camera/ground
    truth state.
    """
    forbidden_terms = {
        "world",
        "camera",
        "cam",
        "target",
        "beacon",
        "ground_truth",
        "ground",
        "position",
        "pan",
        "tilt",
    }

    for func in (add_gaussian_noise, adjust_brightness, adjust_contrast, apply_gaussian_blur):
        params = set(inspect.signature(func).parameters.keys())
        offending = params.intersection(forbidden_terms)
        assert not offending, f"{func.__name__} exposes forbidden parameters: {offending}"


def test_disturbance_functions_reject_invalid_input():
    for func, kwargs in (
        (add_gaussian_noise, {"sigma": 5.0}),
        (adjust_brightness, {"delta": 10.0}),
        (adjust_contrast, {"factor": 1.2}),
        (apply_gaussian_blur, {"ksize": 5, "sigma": 1.5}),
    ):
        raised = False
        try:
            func(None, **kwargs)
        except (ValueError, TypeError):
            raised = True
        assert raised, f"{func.__name__} should reject invalid image input"


if __name__ == "__main__":
    test_gaussian_noise_shape_dtype_and_range()
    print("PASS: test_gaussian_noise_shape_dtype_and_range")
    test_gaussian_noise_reproducible_with_seed()
    print("PASS: test_gaussian_noise_reproducible_with_seed")
    test_gaussian_noise_levels_pinned_values()
    print("PASS: test_gaussian_noise_levels_pinned_values")
    test_brightness_dimmer_and_brighter()
    print("PASS: test_brightness_dimmer_and_brighter")
    test_contrast_reduced_and_increased()
    print("PASS: test_contrast_reduced_and_increased")
    test_gaussian_blur_shape_dtype_and_smoothing()
    print("PASS: test_gaussian_blur_shape_dtype_and_smoothing")
    test_gaussian_blur_even_ksize_is_made_odd()
    print("PASS: test_gaussian_blur_even_ksize_is_made_odd")
    test_disturbance_functions_have_no_ground_truth_parameters()
    print("PASS: test_disturbance_functions_have_no_ground_truth_parameters")
    test_disturbance_functions_reject_invalid_input()
    print("PASS: test_disturbance_functions_reject_invalid_input")
