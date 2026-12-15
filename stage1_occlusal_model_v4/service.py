from __future__ import annotations

import copy
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from .runtime.image_io import decode_png, prepare_rgb
from .runtime.input_io import decode_image_png
from .runtime.model_loader import ModelRuntime, get_runtime
from .runtime.output import OutputDiagnostics, build_prediction
from .runtime.predictor import predict_one
from .schemas import validate_request, validate_response


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RequestLogContext:
    request_id: str


def _log_event(
    context: RequestLogContext | None,
    payload: Mapping[str, Any],
    *,
    level: int = logging.INFO,
) -> None:
    event = dict(payload)
    if context is not None:
        event.setdefault("request_id", context.request_id)
    logger.log(
        level,
        json.dumps(event, ensure_ascii=True, separators=(",", ":")),
    )


def predict_request(
    payload: Mapping[str, Any],
    *,
    log_context: RequestLogContext | None = None,
    request_id: str | None = None,
    runtime: ModelRuntime | None = None,
) -> dict[str, Any]:
    if log_context is None:
        log_context = RequestLogContext(
            request_id=request_id or str(uuid.uuid4())
        )
    total_started = time.monotonic()
    request = validate_request(payload)
    selected_runtime = runtime or get_runtime()

    input_started = time.monotonic()
    png_bytes = decode_image_png(request["image_png_b64"])
    decoded = decode_png(png_bytes)
    _log_event(
        log_context,
        {
            "event": "image_decoded",
            "input_width": decoded.width,
            "input_height": decoded.height,
        },
    )
    input_prep_ms = _elapsed_ms(input_started)

    preprocessing_started = time.monotonic()
    prepared = prepare_rgb(
        decoded,
        selected_runtime.inference_config["preprocess"],
    )
    preprocessing_ms = _elapsed_ms(preprocessing_started)
    expected = selected_runtime.inference_config["expected_input_size"]
    size_matches = (
        prepared.width == int(expected["width"])
        and prepared.height == int(expected["height"])
    )
    _log_event(
        log_context,
        {
            "event": "image_preprocessed",
            "input_width": prepared.width,
            "input_height": prepared.height,
            "expected_width": int(expected["width"]),
            "expected_height": int(expected["height"]),
            "size_matches_expected": size_matches,
            "normalization_applied": prepared.normalization_applied,
        },
    )
    if not size_matches:
        _log_event(
            log_context,
            {
                "event": "input_size_mismatch",
                "input_width": prepared.width,
                "input_height": prepared.height,
                "expected_width": int(expected["width"]),
                "expected_height": int(expected["height"]),
                "model_imgsz": selected_runtime.inference_config["inference"][
                    "imgsz"
                ],
            },
            level=logging.WARNING,
        )

    _log_event(
        log_context,
        {
            "event": "inference_start",
            "model_id": selected_runtime.model_id,
        },
    )
    model_started = time.monotonic()
    result = predict_one(selected_runtime, prepared.image)
    model_predict_ms = _elapsed_ms(model_started)

    postprocessing_started = time.monotonic()
    diagnostics = OutputDiagnostics()
    instance_filter = selected_runtime.inference_config["instance_filter"]
    prediction, detections_count, instances_count = build_prediction(
        result,
        selected_runtime,
        diagnostics=diagnostics,
    )
    response = {
        "schema_version": 1,
        "request": {
            key: copy.deepcopy(value)
            for key, value in request.items()
            if key != "image_png_b64"
        },
        "model": {
            "id": selected_runtime.model_id,
            "adapter": selected_runtime.adapter_id,
        },
        "prediction": prediction,
    }
    validate_response(response)
    postprocessing_ms = _elapsed_ms(postprocessing_started)
    _log_event(
        log_context,
        {
            "event": "request_done",
            "elapsed_ms_total": _elapsed_ms(total_started),
            "yolo_detections_count": detections_count,
            "instances_count": instances_count,
            "model_id": selected_runtime.model_id,
            "thresholds": {
                "conf": selected_runtime.inference_config["inference"]["conf"],
                "instance_filter_enabled": instance_filter["enabled"],
                "mask_nms_iou": instance_filter["mask_nms_iou"],
                "min_visible_pixels": instance_filter["min_visible_pixels"],
                "min_retained_fraction": instance_filter["min_retained_fraction"],
            },
            **diagnostics.log_fields(),
            "stages": {
                "input_prep_ms": input_prep_ms,
                "preprocessing_ms": preprocessing_ms,
                "model_predict_ms": model_predict_ms,
                "postprocessing_ms": postprocessing_ms,
            },
        },
    )
    return response


def preload_runtime() -> ModelRuntime | None:
    if os.environ.get("ML_SEGMENTATION_SKIP_PRELOAD") == "1":
        return None
    started = time.monotonic()
    runtime = get_runtime()
    _log_event(
        None,
        {
            "event": "model_loaded",
            "model_id": runtime.model_id,
            "adapter": runtime.adapter_id,
            "device": runtime.device,
            "elapsed_ms": _elapsed_ms(started),
        },
    )
    return runtime


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


preload_runtime()
