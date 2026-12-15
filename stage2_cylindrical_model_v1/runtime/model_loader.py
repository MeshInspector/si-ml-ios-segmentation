from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from .._defaults import ADAPTER_ID, DEVICE, MODEL_ID


@dataclass(frozen=True)
class ModelRuntime:
    model: Any
    model_id: str
    adapter_id: str
    device: str
    assets_root: Path
    inference_config: dict[str, Any]
    model_info: dict[str, Any]
    class_names: dict[int, str]


_RUNTIME: ModelRuntime | None = None
_RUNTIME_LOCK = Lock()


def get_runtime() -> ModelRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        with _RUNTIME_LOCK:
            if _RUNTIME is None:
                _RUNTIME = build_runtime()
    return _RUNTIME


def build_runtime(
    *,
    assets_root: str | Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> ModelRuntime:
    root = _resolve_assets_root(assets_root)
    checkpoint_path = root / "checkpoints" / "checkpoint.pt"
    config_path = root / "config" / "inference_config.json"
    info_path = root / "model_info.json"
    palette_path = root / "predict_instance_palette.json"
    for path in (checkpoint_path, config_path, info_path, palette_path):
        if not path.is_file():
            raise RuntimeError(f"required model asset is missing: {path}")

    inference_config = _read_json(config_path)
    model_info = _read_json(info_path)
    _validate_static_metadata(inference_config, model_info)

    if model_factory is None:
        from ultralytics import YOLO

        model_factory = YOLO
    model = model_factory(str(checkpoint_path))
    task = getattr(model, "task", None)
    if task != model_info["task"] or task != "segment":
        raise RuntimeError(
            f"checkpoint task mismatch: expected segment, got {task!r}"
        )
    class_names = _normalize_names(getattr(model, "names", None))
    expected_names = {
        index: name for index, name in enumerate(model_info["class_names"])
    }
    if class_names != expected_names:
        raise RuntimeError(
            "checkpoint class names mismatch: "
            f"expected {expected_names}, got {class_names}"
        )
    inner_model = getattr(model, "model", None)
    if inner_model is not None and hasattr(inner_model, "eval"):
        inner_model.eval()

    return ModelRuntime(
        model=model,
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        device=DEVICE,
        assets_root=root,
        inference_config=inference_config,
        model_info=model_info,
        class_names=class_names,
    )


def reset_runtime_for_tests() -> None:
    global _RUNTIME
    with _RUNTIME_LOCK:
        _RUNTIME = None


def _resolve_assets_root(assets_root: str | Path | None) -> Path:
    if assets_root is not None:
        return Path(assets_root).resolve()
    environment_root = os.environ.get("MODEL_ASSETS_ROOT")
    if environment_root:
        return Path(environment_root).resolve()
    return (Path(__file__).resolve().parents[1] / "model_assets").resolve()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read model asset JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"model asset must be a JSON object: {path}")
    return payload


def _normalize_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, list):
        return {index: str(name) for index, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        try:
            return {
                int(index): str(name)
                for index, name in sorted(
                    raw_names.items(),
                    key=lambda item: int(item[0]),
                )
            }
        except (TypeError, ValueError) as exc:
            raise RuntimeError("checkpoint model.names is invalid") from exc
    raise RuntimeError("checkpoint does not expose model.names")


def _validate_static_metadata(
    inference_config: dict[str, Any],
    model_info: dict[str, Any],
) -> None:
    required_info = {
        "schema_version",
        "source_experiment",
        "sha256",
        "dataset_name",
        "model",
        "task",
        "class_names",
        "training",
    }
    missing_info = sorted(required_info - model_info.keys())
    if missing_info:
        raise RuntimeError(f"model_info.json is missing fields: {missing_info}")
    if model_info["schema_version"] != 1:
        raise RuntimeError("model_info.schema_version must be 1")
    if model_info["task"] != "segment":
        raise RuntimeError("model_info.task must be segment")
    if not isinstance(model_info["class_names"], list) or not model_info["class_names"]:
        raise RuntimeError("model_info.class_names must be a non-empty list")
    training = model_info["training"]
    if not isinstance(training, dict):
        raise RuntimeError("model_info.training must be an object")
    for field in ("imgsz", "rect", "mask_ratio"):
        if field not in training:
            raise RuntimeError(f"model_info.training is missing {field}")
    if type(training["imgsz"]) is not int or training["imgsz"] <= 0:
        raise RuntimeError("model_info.training.imgsz must be a positive integer")
    if not isinstance(training["rect"], bool):
        raise RuntimeError("model_info.training.rect must be boolean")
    if type(training["mask_ratio"]) is not int or training["mask_ratio"] <= 0:
        raise RuntimeError(
            "model_info.training.mask_ratio must be a positive integer"
        )

    required_config = {
        "inference",
        "expected_input_size",
        "preprocess",
        "instance_filter",
    }
    missing_config = sorted(required_config - inference_config.keys())
    if missing_config:
        raise RuntimeError(
            f"inference_config.json is missing fields: {missing_config}"
        )
    inference = inference_config["inference"]
    if not isinstance(inference, dict):
        raise RuntimeError("inference must be an object")
    required_inference = {
        "imgsz",
        "rect",
        "retina_masks",
        "conf",
        "iou",
        "agnostic_nms",
    }
    missing_inference = sorted(required_inference - inference.keys())
    if missing_inference:
        raise RuntimeError(
            f"inference config is missing fields: {missing_inference}"
        )
    if type(inference["imgsz"]) is not int or inference["imgsz"] <= 0:
        raise RuntimeError("inference.imgsz must be a positive integer")
    if inference["imgsz"] != training["imgsz"]:
        raise RuntimeError(
            "inference.imgsz must match model_info.training.imgsz"
        )
    if inference.get("retina_masks") is not True:
        raise RuntimeError("inference.retina_masks must be fixed to true")
    if inference.get("rect") is not True:
        raise RuntimeError("inference.rect must be true")
    if not 0.0 <= float(inference["conf"]) <= 1.0:
        raise RuntimeError("inference.conf must be in [0, 1]")
    if not 0.0 <= float(inference["iou"]) <= 1.0:
        raise RuntimeError("inference.iou must be in [0, 1]")
    if not isinstance(inference["agnostic_nms"], bool):
        raise RuntimeError("inference.agnostic_nms must be boolean")
    expected = inference_config["expected_input_size"]
    if not isinstance(expected, dict):
        raise RuntimeError("expected_input_size must be an object")
    if (
        type(expected.get("width")) is not int
        or type(expected.get("height")) is not int
        or expected["width"] <= 0
        or expected["height"] <= 0
    ):
        raise RuntimeError("expected_input_size width and height must be positive")
    preprocess = inference_config["preprocess"]
    if not isinstance(preprocess, dict):
        raise RuntimeError("preprocess must be an object")
    if preprocess.get("grayscale_policy") != "replicate":
        raise RuntimeError("preprocess.grayscale_policy must be replicate")
    if preprocess.get("rgba_policy") != "drop_alpha":
        raise RuntimeError("preprocess.rgba_policy must be drop_alpha")
    normalize = preprocess.get("normalize")
    if not isinstance(normalize, dict):
        raise RuntimeError("preprocess.normalize must be an object")
    enabled = normalize.get("enabled")
    if enabled != "auto" and not isinstance(enabled, bool):
        raise RuntimeError(
            "preprocess.normalize.enabled must be auto, true, or false"
        )
    mode = normalize.get("mode")
    if mode not in {"percentile", "fixed"}:
        raise RuntimeError(
            "preprocess.normalize.mode must be percentile or fixed"
        )
    if mode == "percentile":
        low = float(normalize.get("percentile_low", -1))
        high = float(normalize.get("percentile_high", -1))
        if not 0.0 <= low < high <= 100.0:
            raise RuntimeError(
                "preprocess percentile bounds must satisfy "
                "0 <= low < high <= 100"
            )
    elif normalize.get("fixed_min") is None or normalize.get("fixed_max") is None:
        raise RuntimeError(
            "preprocess.normalize fixed mode requires fixed_min and fixed_max"
        )
    elif float(normalize["fixed_max"]) <= float(normalize["fixed_min"]):
        raise RuntimeError(
            "preprocess.normalize.fixed_max must be greater than fixed_min"
        )
    instance_filter = inference_config["instance_filter"]
    if not isinstance(instance_filter, dict):
        raise RuntimeError("instance_filter must be an object")
    if not isinstance(instance_filter.get("enabled"), bool):
        raise RuntimeError("instance_filter.enabled must be boolean")
    if not 0.0 < float(instance_filter.get("mask_nms_iou", 0)) <= 1.0:
        raise RuntimeError("instance_filter.mask_nms_iou must be in (0, 1]")
    if (
        type(instance_filter.get("min_visible_pixels")) is not int
        or instance_filter["min_visible_pixels"] < 1
    ):
        raise RuntimeError("instance_filter.min_visible_pixels must be >= 1")
    retained = float(instance_filter.get("min_retained_fraction", -1))
    if not 0.0 <= retained <= 1.0:
        raise RuntimeError(
            "instance_filter.min_retained_fraction must be in [0, 1]"
        )
