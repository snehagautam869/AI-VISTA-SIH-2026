"""
AI-VISTA: Image Disturbance Utilities
Problem Statement: SIH26169 (Smart India Hackathon 2026)
Step 5B: Detection Robustness Evaluation - Disturbance Layer.

Pure image-space transformations used to stress-test the beacon detector.

CRITICAL ARCHITECTURE CONTRACT:
  - Each function accepts ONLY an image (numpy array) plus scalar disturbance
    parameters (and an optional random seed for reproducibility).
  - NONE of these functions may access beacon world coordinates, camera
    position/pan/tilt, simulation state, or any ground truth.
  - Each function returns a NEW image of the same shape/dtype as the input;
    the input image is never mutated in place.

These utilities are intentionally simple, deterministic (given a seed), and
free of any dependency on the simulation/camera/detection packages.
"""

from typing import Optional
import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> None:
    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("image must be a valid numpy.ndarray")


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    mean: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Add zero-mean (by default) Gaussian sensor noise to an image.

    Args:
        image: Input image (H x W or H x W x C), any numeric dtype (typically uint8).
        sigma: Standard deviation of the Gaussian noise (pixel intensity units).
        mean: Mean of the Gaussian noise (default: 0.0).
        seed: Optional seed for deterministic/reproducible noise generation.

    Returns:
        np.ndarray: New noisy image, same shape/dtype as input, clipped to valid range.
    """
    _validate_image(image)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean, scale=sigma, size=image.shape)
    noisy = image.astype(np.float32) + noise
    clipped = np.clip(noisy, 0, 255)
    return clipped.astype(image.dtype)


def adjust_brightness(image: np.ndarray, delta: float) -> np.ndarray:
    """
    Apply a uniform brightness shift to an image.

    Args:
        image: Input image, any numeric dtype (typically uint8).
        delta: Additive brightness offset (positive = brighter, negative = dimmer).

    Returns:
        np.ndarray: New brightness-adjusted image, same shape/dtype as input, clipped.
    """
    _validate_image(image)
    adjusted = image.astype(np.float32) + float(delta)
    clipped = np.clip(adjusted, 0, 255)
    return clipped.astype(image.dtype)


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Scale image contrast around the mid-gray point (127.5).

    Args:
        image: Input image, any numeric dtype (typically uint8).
        factor: Contrast scale factor. factor < 1.0 reduces contrast,
                factor > 1.0 increases contrast, factor == 1.0 is a no-op.

    Returns:
        np.ndarray: New contrast-adjusted image, same shape/dtype as input, clipped.
    """
    _validate_image(image)
    midpoint = 127.5
    adjusted = (image.astype(np.float32) - midpoint) * float(factor) + midpoint
    clipped = np.clip(adjusted, 0, 255)
    return clipped.astype(image.dtype)


def apply_gaussian_blur(image: np.ndarray, ksize: int = 5, sigma: float = 1.5) -> np.ndarray:
    """
    Apply a Gaussian blur to an image.

    Args:
        image: Input image, any numeric dtype (typically uint8).
        ksize: Kernel size (will be forced to the nearest odd value >= 1).
        sigma: Gaussian kernel standard deviation.

    Returns:
        np.ndarray: New blurred image, same shape/dtype as input.
    """
    _validate_image(image)
    k = int(ksize)
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1  # cv2.GaussianBlur requires an odd kernel size
    return cv2.GaussianBlur(image, (k, k), sigmaX=float(sigma))


def add_salt_and_pepper_noise(
    image: np.ndarray,
    amount: float = 0.02,
    salt_vs_pepper: float = 0.5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Add impulse (salt-and-pepper) noise: a fraction of pixels are driven to
    pure white (salt) or pure black (pepper), independent of their original
    value. Models dead/hot sensor pixels and transmission dropouts.

    Args:
        image: Input image (H x W or H x W x C), any numeric dtype (typically uint8).
        amount: Fraction of pixels (0.0-1.0) to corrupt (default: 0.02 == 2%).
        salt_vs_pepper: Fraction of the corrupted pixels that become salt
            (white) rather than pepper (black) (default: 0.5).
        seed: Optional seed for deterministic/reproducible noise generation.

    Returns:
        np.ndarray: New image, same shape/dtype as input, with impulse noise applied.
    """
    _validate_image(image)
    rng = np.random.default_rng(seed)
    noisy = image.copy()

    h, w = image.shape[0], image.shape[1]
    num_pixels = int(round(float(amount) * h * w))
    if num_pixels <= 0:
        return noisy

    ys = rng.integers(0, h, size=num_pixels)
    xs = rng.integers(0, w, size=num_pixels)
    is_salt = rng.random(num_pixels) < float(salt_vs_pepper)

    salt_value = 255
    pepper_value = 0

    if noisy.ndim == 3:
        noisy[ys[is_salt], xs[is_salt], :] = salt_value
        noisy[ys[~is_salt], xs[~is_salt], :] = pepper_value
    else:
        noisy[ys[is_salt], xs[is_salt]] = salt_value
        noisy[ys[~is_salt], xs[~is_salt]] = pepper_value

    return noisy


def add_poisson_noise(
    image: np.ndarray,
    scale: float = 1.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Add signal-dependent Poisson (photon shot) noise. Unlike additive
    Gaussian noise, the noise variance scales with pixel brightness --
    brighter regions (e.g. the beacon spot) are relatively less noisy than
    dark background, mirroring real optical sensor shot noise.

    Args:
        image: Input image (H x W or H x W x C), any numeric dtype (typically uint8).
        scale: Simulated photon budget scale factor. Larger values simulate
            more collected photons (less relative noise); smaller values
            simulate a weaker optical signal (more relative noise).
            Default: 1.0.
        seed: Optional seed for deterministic/reproducible noise generation.

    Returns:
        np.ndarray: New noisy image, same shape/dtype as input, clipped to valid range.
    """
    _validate_image(image)
    rng = np.random.default_rng(seed)

    peak = max(1e-6, float(scale)) * 255.0
    img_f = image.astype(np.float64) / 255.0 * peak
    noisy = rng.poisson(img_f).astype(np.float64)
    noisy = noisy / peak * 255.0
    clipped = np.clip(noisy, 0, 255)
    return clipped.astype(image.dtype)
