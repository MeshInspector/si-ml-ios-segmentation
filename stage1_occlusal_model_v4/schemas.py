from __future__ import annotations

from typing import Any, Mapping

from jsonschema import Draft202012Validator


class ClientInputError(ValueError):
    """Raised when a client request violates the public input contract."""


REQUEST_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["image_png_b64"],
    "properties": {
        "image_png_b64": {"type": "string", "minLength": 1},
    },
    "additionalProperties": True,
}

RESPONSE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["schema_version", "request", "model", "prediction"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": 1},
        "request": {"type": "object"},
        "model": {
            "type": "object",
            "required": ["id", "adapter"],
            "additionalProperties": False,
            "properties": {
                "id": {"type": "string", "minLength": 1},
                "adapter": {"type": "string", "minLength": 1},
            },
        },
        "prediction": {
            "type": "object",
            "required": [
                "instance_mask_png_b64",
                "mask_encoding",
                "instances",
            ],
            "additionalProperties": False,
            "properties": {
                "instance_mask_png_b64": {"type": "string", "minLength": 1},
                "mask_encoding": {
                    "type": "object",
                    "required": ["background"],
                    "additionalProperties": False,
                    "properties": {
                        "background": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0, "maximum": 255},
                            "minItems": 3,
                            "maxItems": 3,
                        },
                    },
                },
                "instances": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": [
                            "instance_id",
                            "color",
                            "class_id",
                            "class_name",
                            "confidence",
                        ],
                        "additionalProperties": False,
                        "properties": {
                            "instance_id": {"type": "integer", "minimum": 1},
                            "color": {
                                "type": "array",
                                "items": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 255,
                                },
                                "minItems": 3,
                                "maxItems": 3,
                            },
                            "class_id": {"type": "integer", "minimum": 0},
                            "class_name": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                    },
                },
            },
        },
    },
}

REQUEST_VALIDATOR = Draft202012Validator(REQUEST_SCHEMA)
RESPONSE_VALIDATOR = Draft202012Validator(RESPONSE_SCHEMA)


def validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ClientInputError("request must be a JSON object")
    errors = sorted(REQUEST_VALIDATOR.iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        raise ClientInputError(_format_error(errors[0]))
    return dict(payload)


def validate_response(payload: dict[str, Any]) -> None:
    errors = sorted(RESPONSE_VALIDATOR.iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        raise RuntimeError(f"invalid Lambda response: {_format_error(errors[0])}")


def _format_error(error: Any) -> str:
    path = ".".join(str(part) for part in error.absolute_path)
    return f"{path}: {error.message}" if path else str(error.message)
