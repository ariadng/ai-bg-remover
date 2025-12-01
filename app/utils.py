import base64
import io
import logging
from PIL import Image

logger = logging.getLogger(__name__)


def decode_base64_image(base64_string: str) -> Image.Image:
    """Decode base64 string to PIL Image."""
    if "," in base64_string:
        base64_string = base64_string.split(",", 1)[1]
    image_bytes = base64.b64decode(base64_string)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def image_to_bytes(image: Image.Image, output_format: str = "webp") -> bytes:
    """Convert PIL Image to bytes in specified format."""
    buffer = io.BytesIO()
    fmt = output_format.upper()
    if fmt == "WEBP":
        image.save(buffer, format="WEBP", quality=90)
    else:
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def resize_if_needed(image: Image.Image, max_size: int | None) -> Image.Image:
    """Resize image if max_size is specified and image exceeds it."""
    if max_size is None:
        return image
    width, height = image.size
    if width <= max_size and height <= max_size:
        return image
    if width > height:
        new_width = max_size
        new_height = int(height * max_size / width)
    else:
        new_height = max_size
        new_width = int(width * max_size / height)
    return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
