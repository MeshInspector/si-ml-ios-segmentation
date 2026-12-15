from __future__ import annotations

import base64
import json
import logging
import os
import uuid
from typing import Any, Mapping

from .schemas import ClientInputError


def _configure_logging() -> None:
    configured_level = getattr(
        logging,
        os.environ.get("LOG_LEVEL", "INFO").upper(),
        None,
    )
    level = configured_level if isinstance(configured_level, int) else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    for handler in root.handlers:
        handler.setLevel(level)


_configure_logging()

_record_factory = logging.getLogRecordFactory()


def _add_log_fields(*args, **kwargs):
    record = _record_factory(*args, **kwargs)
    record.__dict__["service.name"] = os.environ.get("SERVICE_NAME")
    record.environment = os.environ.get("ENVIRONMENT")
    return record


logging.setLogRecordFactory(_add_log_fields)
logger = logging.getLogger(__name__)

# Service import can preload the model and emit model_loaded during cold start.
# Configure the Lambda root logger before importing it.
from .service import RequestLogContext, predict_request  # noqa: E402


def _error_response(error_type: str, message: str) -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message}}


def _parse_event_payload(event: Any) -> dict[str, Any]:
    if not isinstance(event, Mapping):
        raise ClientInputError(
            f"Lambda event must be object, got {type(event)}"
        )

    if "body" not in event:
        return dict(event)

    body = event.get("body")
    if body is None:
        raise ClientInputError("event.body is null")
    if isinstance(body, Mapping):
        return dict(body)
    if isinstance(body, (bytes, bytearray)):
        try:
            body_text = bytes(body).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ClientInputError(
                f"event.body UTF-8 decode failed: {exc}"
            ) from exc
        return _parse_json_object(body_text)
    if not isinstance(body, str):
        raise ClientInputError(
            f"event.body must be string/object, got {type(body)}"
        )

    if bool(event.get("isBase64Encoded", False)):
        try:
            body = base64.b64decode(body, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ClientInputError(
                f"event.body base64 decode failed: {exc}"
            ) from exc
        except Exception as exc:
            raise ClientInputError(
                f"event.body base64 decode failed: {exc}"
            ) from exc
    return _parse_json_object(body)


def _parse_json_object(raw_json: str) -> dict[str, Any]:
    payload = json.loads(raw_json)
    if not isinstance(payload, Mapping):
        raise ClientInputError("event.body must decode to a JSON object")
    return dict(payload)


def _request_id_from_context(context: Any) -> str:
    raw = getattr(context, "aws_request_id", None)
    text = str(raw).strip() if raw is not None else ""
    return text or str(uuid.uuid4())


def _request_start_event(
    request_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "request_start",
        "request_id": request_id,
        "request_keys": sorted(str(key) for key in payload),
    }
    for key in ("case_id", "jaw", "metadata"):
        if key in payload:
            event[key] = payload[key]
    return event


def _log_client_error(
    *,
    request_id: str,
    field: str,
    reason: str,
    message: str,
) -> None:
    logger.warning(
        json.dumps(
            {
                "event": "client_input_error",
                "request_id": request_id,
                "field": field,
                "reason": reason,
                "message": message,
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
    )


def handler(event: Any, context: Any) -> dict[str, Any]:
    request_id = _request_id_from_context(context)
    case_id = None
    try:
        payload = _parse_event_payload(event)
        start_event = _request_start_event(request_id, payload)
        case_id = start_event.get("case_id")
        logger.info(
            json.dumps(
                start_event,
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        return predict_request(
            payload,
            log_context=RequestLogContext(request_id=request_id),
        )
    except ClientInputError as exc:
        _log_client_error(
            request_id=request_id,
            field="request",
            reason=exc.__class__.__name__,
            message=str(exc),
        )
        return _error_response(exc.__class__.__name__, str(exc))
    except json.JSONDecodeError as exc:
        _log_client_error(
            request_id=request_id,
            field="body",
            reason=exc.__class__.__name__,
            message=str(exc),
        )
        return _error_response(exc.__class__.__name__, str(exc))
    except Exception:
        logger.exception(
            json.dumps(
                {
                    "event": "server_error",
                    "request_id": request_id,
                    "case_id": case_id,
                },
                ensure_ascii=True,
                separators=(",", ":"),
            )
        )
        return _error_response("ServerError", "internal inference error")
