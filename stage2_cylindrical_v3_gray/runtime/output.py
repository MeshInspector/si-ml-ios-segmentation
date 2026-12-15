from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .model_loader import ModelRuntime


@dataclass
class OutputDiagnostics:
    original_pixels: dict[int, int] = field(default_factory=dict)
    visible_pixels: dict[int, int] = field(default_factory=dict)
    instances: list[dict[str, Any]] = field(default_factory=list)
    filtered: dict[int, dict[str, Any]] = field(default_factory=dict)

    def exclude(self, candidate: dict[str, Any], reason: str) -> None:
        index = int(candidate["index"])
        entry = {
            "class_name": str(candidate["class_name"]),
            "confidence": round(float(candidate["confidence"]), 4),
            "original_pixels": self.original_pixels[index],
            "reason": reason,
        }
        if index in self.visible_pixels:
            entry["visible_pixels_at_filter"] = self.visible_pixels[index]
        self.filtered[index] = entry

    def log_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"instances": self.instances}
        if self.filtered:
            fields["filtered"] = [
                self.filtered[index] for index in sorted(self.filtered)
            ]
        return fields


@lru_cache(maxsize=4)
def load_palette(palette_path: str) -> dict[str, Any]:
    payload = json.loads(Path(palette_path).read_text(encoding="utf-8"))
    if payload.get("palette_version") != 1:
        raise RuntimeError(
            f"unsupported palette_version: {payload.get('palette_version')!r}"
        )
    background = _rgb(payload.get("background"), "palette.background")
    raw_instances = payload.get("instances")
    if not isinstance(raw_instances, dict) or not raw_instances:
        raise RuntimeError("palette.instances must be a non-empty mapping")

    palette: dict[int, tuple[int, int, int]] = {}
    used = {background}
    for raw_id, raw_color in raw_instances.items():
        instance_id = int(raw_id)
        if instance_id <= 0:
            raise RuntimeError("palette instance ids must be positive")
        color = _rgb(raw_color, f"palette.instances.{instance_id}")
        if color in used:
            raise RuntimeError(f"duplicate palette color: {list(color)}")
        palette[instance_id] = color
        used.add(color)
    if sorted(palette) != list(range(1, max(palette) + 1)):
        raise RuntimeError("palette instance ids must be contiguous from 1")
    return {
        "palette_version": int(payload["palette_version"]),
        "background": background,
        "instances": palette,
    }


def build_prediction(
    result: Any,
    runtime: ModelRuntime,
    *,
    diagnostics: OutputDiagnostics | None = None,
) -> tuple[dict[str, Any], int, int]:
    height, width = (int(value) for value in result.orig_shape)
    masks = scaled_result_masks(result)
    candidates = _result_candidates(result, runtime.class_names, masks)
    detections_count = len(candidates)
    palette_path = runtime.assets_root / "predict_instance_palette.json"
    palette = load_palette(str(palette_path))
    background = palette["background"]
    instance_mask = np.zeros((height, width, 3), dtype=np.uint8)
    if background != (0, 0, 0):
        instance_mask[:] = np.asarray(background, dtype=np.uint8)

    visible: list[dict[str, Any]] = []
    if candidates and masks is not None:
        visible, winner_map = compose_instance_candidates(
            candidates,
            masks,
            (height, width),
            runtime.inference_config["instance_filter"],
            diagnostics=diagnostics,
        )
        for instance_id, candidate in enumerate(visible, start=1):
            color = instance_color(instance_id, palette)
            candidate["instance_id"] = instance_id
            candidate["color"] = color
            output_mask = winner_map == candidate["index"]
            instance_mask[output_mask] = np.asarray(
                color,
                dtype=np.uint8,
            )
            if diagnostics is not None:
                index = int(candidate["index"])
                diagnostics.instances.append(
                    {
                        "instance_id": instance_id,
                        "class_name": str(candidate["class_name"]),
                        "confidence": round(float(candidate["confidence"]), 4),
                        "original_pixels": diagnostics.original_pixels[index],
                        "visible_pixels_at_filter": diagnostics.visible_pixels[index],
                        "output_pixels": int(np.count_nonzero(output_mask)),
                    }
                )

    prediction = {
        "instance_mask_png_b64": base64.b64encode(
            encode_png(instance_mask)
        ).decode("ascii"),
        "mask_encoding": {
            "background": list(background),
        },
        "instances": [
            {
                "instance_id": int(candidate["instance_id"]),
                "color": list(candidate["color"]),
                "class_id": int(candidate["class_id"]),
                "class_name": str(candidate["class_name"]),
                "confidence": float(candidate["confidence"]),
            }
            for candidate in visible
        ],
    }
    return prediction, detections_count, len(visible)


def encode_png(mask: np.ndarray) -> bytes:
    output = io.BytesIO()
    Image.fromarray(mask).save(output, format="PNG")
    return output.getvalue()


def instance_color(
    instance_id: int,
    palette: dict[str, Any],
) -> tuple[int, int, int]:
    if instance_id <= 0:
        raise ValueError("instance_id must be positive")
    fixed: dict[int, tuple[int, int, int]] = palette["instances"]
    if instance_id in fixed:
        return fixed[instance_id]

    used = {palette["background"], *fixed.values()}
    fallback: dict[int, tuple[int, int, int]] = {}
    value = 1
    for current_id in range(max(fixed) + 1, instance_id + 1):
        while True:
            color = (
                50 + (value * 73) % 206,
                50 + (value * 151) % 206,
                50 + (value * 199) % 206,
            )
            value += 1
            if color not in used:
                fallback[current_id] = color
                used.add(color)
                break
    return fallback[instance_id]


def scaled_result_masks(result: Any) -> np.ndarray | None:
    boxes = result.boxes
    masks = result.masks
    box_count = len(boxes) if boxes is not None else 0
    if box_count == 0:
        if masks is not None and masks.data is not None and len(masks.data) != 0:
            raise RuntimeError("YOLO returned masks without boxes")
        return None
    if masks is None or masks.data is None:
        raise RuntimeError("YOLO returned non-empty boxes without segmentation masks")
    if len(masks.data) != box_count:
        raise RuntimeError(
            f"YOLO result count mismatch: boxes={box_count}, masks={len(masks.data)}"
        )

    height, width = (int(value) for value in result.orig_shape)
    data = masks.data
    if data.ndim == 2:
        data = data[None, ...]
    if tuple(data.shape[-2:]) == (height, width):
        return data.detach().cpu().numpy() > 0

    from ultralytics.utils.ops import scale_masks

    scaled = scale_masks(
        data.float()[:, None, :, :],
        (height, width),
        padding=True,
        mode="bilinear",
    )
    return scaled[:, 0].detach().cpu().numpy() > 0.5


def compose_instance_candidates(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    shape: tuple[int, int],
    instance_filter: dict[str, Any],
    *,
    diagnostics: OutputDiagnostics | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    height, width = shape
    active = []
    for candidate in candidates:
        index = int(candidate["index"])
        if diagnostics is not None:
            diagnostics.original_pixels[index] = int(np.count_nonzero(masks[index]))
            nonempty = diagnostics.original_pixels[index] > 0
        else:
            nonempty = bool(masks[index].any())
        if nonempty:
            active.append(candidate)
        elif diagnostics is not None:
            diagnostics.exclude(candidate, "empty_mask")
    filter_enabled = bool(instance_filter.get("enabled", False))
    if filter_enabled:
        active = _mask_nms(
            active,
            masks,
            float(instance_filter["mask_nms_iou"]),
            diagnostics=diagnostics,
        )

    winner_map = _build_winner_map(active, masks, (height, width))
    retained: list[dict[str, Any]] = []
    for candidate in active:
        index = int(candidate["index"])
        visible_pixels = int(np.count_nonzero(winner_map == index))
        if diagnostics is not None:
            diagnostics.visible_pixels[index] = visible_pixels
        if visible_pixels == 0:
            if diagnostics is not None:
                diagnostics.exclude(candidate, "fully_occluded")
            continue
        if filter_enabled:
            original_pixels = (
                diagnostics.original_pixels[index]
                if diagnostics is not None
                else int(np.count_nonzero(masks[index]))
            )
            retained_fraction = visible_pixels / original_pixels
            if visible_pixels < int(instance_filter["min_visible_pixels"]):
                if diagnostics is not None:
                    diagnostics.exclude(candidate, "min_visible_pixels")
                continue
            if retained_fraction < float(
                instance_filter["min_retained_fraction"]
            ):
                if diagnostics is not None:
                    diagnostics.exclude(candidate, "min_retained_fraction")
                continue
        retained.append(candidate)

    if len(retained) != len(active):
        # Rebuild only from survivors; excluded candidates are not reconsidered.
        winner_map = _build_winner_map(retained, masks, (height, width))
    retained.sort(
        key=lambda item: (int(item["left_rank"]), int(item["index"]))
    )
    return retained, winner_map


def _result_candidates(
    result: Any,
    class_names: dict[int, str],
    masks: np.ndarray | None,
) -> list[dict[str, Any]]:
    if masks is None:
        return []
    boxes = result.boxes
    xyxy = boxes.xyxy.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    confidence = boxes.conf.detach().cpu().numpy()
    count = len(masks)
    if len(xyxy) != count or len(classes) != count or len(confidence) != count:
        raise RuntimeError(
            "YOLO box tensors disagree: "
            f"xyxy={len(xyxy)}, cls={len(classes)}, "
            f"conf={len(confidence)}, masks={count}"
        )

    candidates = []
    for index, box in enumerate(xyxy):
        class_id = int(classes[index])
        candidates.append(
            {
                "index": index,
                "center_x": (float(box[0]) + float(box[2])) / 2.0,
                "bbox": tuple(float(value) for value in box),
                "class_id": class_id,
                "class_name": class_names.get(class_id, str(class_id)),
                "confidence": float(confidence[index]),
            }
        )
    ordered = sorted(
        candidates,
        key=lambda item: (item["center_x"], item["index"]),
    )
    for left_rank, candidate in enumerate(ordered):
        candidate["left_rank"] = left_rank
    return candidates


def _mask_nms(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    threshold: float,
    *,
    diagnostics: OutputDiagnostics | None = None,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(item["confidence"]),
            int(item["left_rank"]),
            int(item["index"]),
        ),
    )
    for candidate in ordered:
        duplicate = False
        for previous in kept:
            if not _bbox_intersects(candidate["bbox"], previous["bbox"]):
                continue
            if _mask_iou(
                masks[int(candidate["index"])],
                masks[int(previous["index"])],
            ) >= threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
        elif diagnostics is not None:
            diagnostics.exclude(candidate, "mask_nms")
    return kept


def _build_winner_map(
    candidates: list[dict[str, Any]],
    masks: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    winner_map = np.full(shape, -1, dtype=np.int32)
    ordered = sorted(
        candidates,
        key=lambda item: (
            float(item["confidence"]),
            int(item["left_rank"]),
            int(item["index"]),
        ),
    )
    for candidate in ordered:
        index = int(candidate["index"])
        winner_map[masks[index]] = index
    return winner_map


def _bbox_intersects(first: tuple[float, ...], second: tuple[float, ...]) -> bool:
    return (
        max(first[0], second[0]) < min(first[2], second[2])
        and max(first[1], second[1]) < min(first[3], second[3])
    )


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.count_nonzero(first & second))
    if intersection == 0:
        return 0.0
    union = int(np.count_nonzero(first | second))
    return intersection / union


def _rgb(value: Any, field: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise RuntimeError(f"{field} must be [R, G, B]")
    if any(
        isinstance(channel, bool)
        or not isinstance(channel, int)
        or not 0 <= channel <= 255
        for channel in value
    ):
        raise RuntimeError(f"{field} channels must be integers in [0, 255]")
    return int(value[0]), int(value[1]), int(value[2])
