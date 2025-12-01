import io
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel

from app.model import load_model, remove_background
from app.utils import decode_base64_image, image_to_bytes, resize_if_needed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", 10485760))
PORT = int(os.getenv("PORT", 9001))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="BiRefNet Background Remover", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImageRequest(BaseModel):
    image: str


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/remove-bg")
async def remove_bg(
    request: Request,
    image: UploadFile | None = File(None),
    output_format: Literal["webp", "png"] = "webp",
    max_size: int | None = None,
):
    """Remove background from image. Accepts multipart file or JSON with base64."""
    try:
        pil_image = await _get_image(request, image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        result = remove_background(pil_image)
        result = resize_if_needed(result, max_size)
        output_bytes = image_to_bytes(result, output_format)
    except Exception as e:
        logger.exception("Processing failed")
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")

    media_type = f"image/{output_format}"
    return Response(content=output_bytes, media_type=media_type)


async def _get_image(request: Request, file: UploadFile | None) -> Image.Image:
    """Extract image from multipart upload or JSON base64."""
    if file is not None:
        content = await file.read()
        if len(content) > MAX_IMAGE_SIZE:
            raise HTTPException(status_code=413, detail="Image exceeds size limit")
        try:
            return Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise ValueError("Invalid image file")

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = await request.json()
            base64_string = body.get("image")
            if not base64_string:
                raise ValueError("Missing 'image' field in JSON body")
            return decode_base64_image(base64_string)
        except ValueError:
            raise
        except Exception:
            raise ValueError("Invalid JSON or base64 image")

    raise ValueError("Provide image as multipart file or JSON with base64")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
