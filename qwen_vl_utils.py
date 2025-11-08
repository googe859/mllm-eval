"""
Minimal local replacement for the `qwen_vl_utils` helper used by Qwen-VL
examples.  It extracts image/video references from the chat-style message list
produced in `vllm_infer_new.py` and loads the resources into the formats
expected by vLLM.

Only the `process_vision_info` utility is implemented here because that is the
only functionality the repository relies on.  The implementation loads images
via Pillow and returns them as a list of RGB PIL.Image objects.  Videos are not
used in the current datasets, but the helper keeps the interface compatible by
returning an empty list for them.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image


def _load_image(image_field) -> Image.Image:
    """Load an image from various supported representations."""
    if isinstance(image_field, Image.Image):
        return image_field.convert("RGB")

    if isinstance(image_field, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_field)).convert("RGB")

    if isinstance(image_field, str):
        image_path = Path(image_field)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image path not found: {image_field}")
        return Image.open(image_path).convert("RGB")

    raise TypeError(f"Unsupported image field type: {type(image_field)!r}")


def process_vision_info(conversation: Iterable[dict]) -> Tuple[List[Image.Image], List]:
    """Extract image/video payloads from a conversation structure.

    Parameters
    ----------
    conversation:
        Iterable of chat messages.  Each message can include a ``content`` list
        with entries of the form ``{"type": "image", "image": <data>}``.

    Returns
    -------
    Tuple[List[Image.Image], List]
        The first element contains the loaded images as RGB ``PIL.Image``
        objects.  The second element is reserved for videos (unused here) and
        remains an empty list so that the return signature matches the original
        helper from Qwen-VL.
    """

    image_inputs: List[Image.Image] = []
    video_inputs: List = []  # Placeholder for API compatibility.

    for message in conversation:
        contents = message.get("content")
        if not isinstance(contents, list):
            continue
        for content in contents:
            if not isinstance(content, dict):
                continue
            if content.get("type") == "image":
                image_inputs.append(_load_image(content.get("image")))
            elif content.get("type") == "video":
                # The repo currently does not rely on video inputs, but keep the
                # placeholder for interface compatibility.
                video_inputs.append(content.get("video"))

    return image_inputs, video_inputs


__all__ = ["process_vision_info"]
