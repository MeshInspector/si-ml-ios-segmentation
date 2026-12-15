from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from ..schemas import ClientInputError


@dataclass(frozen=True)
class DecodedImage:
    array: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class PreparedImage:
    image: Image.Image
    width: int
    height: int
    normalization_applied: bool


def decode_png(png_bytes: bytes) -> DecodedImage:
    try:
        with Image.open(io.BytesIO(png_bytes)) as image:
            if image.format != "PNG":
                raise ClientInputError("the input image must be encoded as PNG")
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ClientInputError("PNG dimensions must be positive")
            image.load()
            array = np.asarray(image).copy()
    except ClientInputError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ClientInputError("the input PNG cannot be decoded") from exc
    return DecodedImage(array=array, width=int(width), height=int(height))


def prepare_rgb(decoded: DecodedImage, preprocess_config: dict[str, Any]) -> PreparedImage:
    array = decoded.array
    if array.ndim == 2:
        rgb, normalized = _grayscale_to_rgb(array, preprocess_config)
    elif array.ndim == 3 and array.shape[2] == 1:
        rgb, normalized = _grayscale_to_rgb(array[..., 0], preprocess_config)
    elif array.ndim == 3 and array.shape[2] == 3:
        rgb, normalized = _ensure_uint8(array, preprocess_config)
    elif array.ndim == 3 and array.shape[2] == 4:
        rgba_policy = preprocess_config.get("rgba_policy", "drop_alpha")
        if rgba_policy != "drop_alpha":
            raise RuntimeError(f"unsupported preprocess.rgba_policy: {rgba_policy}")
        rgb, normalized = _ensure_uint8(array[..., :3], preprocess_config)
    else:
        raise ClientInputError(f"unsupported PNG image shape: {array.shape}")

    return PreparedImage(
        image=Image.fromarray(rgb).convert("RGB"),
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
        normalization_applied=normalized,
    )


def _grayscale_to_rgb(
    array: np.ndarray,
    preprocess_config: dict[str, Any],
) -> tuple[np.ndarray, bool]:
    policy = preprocess_config.get("grayscale_policy", "replicate")
    if policy != "replicate":
        raise RuntimeError(f"unsupported preprocess.grayscale_policy: {policy}")
    gray, normalized = _ensure_uint8(array, preprocess_config)
    return np.stack([gray, gray, gray], axis=-1), normalized


def _ensure_uint8(
    array: np.ndarray,
    preprocess_config: dict[str, Any],
) -> tuple[np.ndarray, bool]:
    normalize_config = preprocess_config.get("normalize", {}) or {}
    should_normalize = _should_normalize(array, normalize_config)
    if not should_normalize:
        if array.dtype != np.uint8:
            raise ClientInputError(
                "preprocess.normalize.enabled=false requires uint8 input; "
                f"got {array.dtype}"
            )
        return array.copy(), False

    mode = normalize_config.get("mode", "percentile")
    array_f = array.astype(np.float32)
    if mode == "fixed":
        low = normalize_config.get("fixed_min")
        high = normalize_config.get("fixed_max")
        if low is None or high is None:
            raise RuntimeError(
                "preprocess.normalize.mode=fixed requires fixed_min and fixed_max"
            )
        low_f, high_f = float(low), float(high)
    elif mode == "percentile":
        percentile_low = float(normalize_config.get("percentile_low", 0))
        percentile_high = float(normalize_config.get("percentile_high", 100))
        valid = _valid_pixels(array_f, normalize_config)
        if valid.size == 0:
            low_f, high_f = 0.0, 1.0
        else:
            low_f, high_f = np.percentile(
                valid,
                [percentile_low, percentile_high],
            ).astype(float)
    else:
        raise RuntimeError(f"unsupported preprocess.normalize.mode: {mode}")

    if high_f <= low_f:
        if low_f > 0:
            high_f = low_f
            low_f = 0.0
        else:
            high_f = low_f + 1.0
    output = np.clip((array_f - low_f) / (high_f - low_f), 0.0, 1.0)
    return (output * 255.0 + 0.5).astype(np.uint8), True


def _should_normalize(array: np.ndarray, normalize_config: dict[str, Any]) -> bool:
    enabled = normalize_config.get("enabled", True)
    if isinstance(enabled, str):
        value = enabled.strip().lower()
        if value == "auto":
            return array.dtype != np.uint8
        if value in {"true", "1", "yes", "on"}:
            return True
        if value in {"false", "0", "no", "off"}:
            return False
        raise RuntimeError(
            f"unsupported preprocess.normalize.enabled: {enabled}"
        )
    return bool(enabled)


def _valid_pixels(array_f: np.ndarray, normalize_config: dict[str, Any]) -> np.ndarray:
    valid = array_f[np.isfinite(array_f)]
    background_value = normalize_config.get("background_value")
    if background_value is None or valid.size == 0:
        return valid
    non_background = valid[valid != float(background_value)]
    return non_background if non_background.size else valid
