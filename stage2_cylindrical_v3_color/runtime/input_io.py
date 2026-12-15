from __future__ import annotations

import base64
import binascii

from ..schemas import ClientInputError


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def decode_image_png(encoded_image: str) -> bytes:
    try:
        png_bytes = base64.b64decode(encoded_image, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ClientInputError("image_png_b64 is not valid base64") from exc
    if not png_bytes:
        raise ClientInputError("image_png_b64 decodes to an empty image")
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise ClientInputError("image_png_b64 does not contain PNG bytes")
    return png_bytes
