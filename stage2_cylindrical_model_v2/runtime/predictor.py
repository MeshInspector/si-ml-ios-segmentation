from __future__ import annotations

from typing import Any

from PIL import Image

from .model_loader import ModelRuntime


def predict_one(runtime: ModelRuntime, image: Image.Image) -> Any:
    inference = runtime.inference_config["inference"]
    results = runtime.model.predict(
        source=image,
        imgsz=inference["imgsz"],
        conf=inference["conf"],
        iou=inference["iou"],
        device=runtime.device,
        rect=inference["rect"],
        retina_masks=inference["retina_masks"],
        agnostic_nms=inference["agnostic_nms"],
        verbose=False,
        stream=False,
    )
    if not isinstance(results, list):
        results = list(results)
    if len(results) != 1:
        raise RuntimeError(
            f"single-image inference returned {len(results)} results"
        )
    return results[0]
