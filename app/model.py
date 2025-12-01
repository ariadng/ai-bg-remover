import logging
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "ZhengPeng7/BiRefNet")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE = (1024, 1024)

_model = None
_device = None


def load_model():
    """Load BiRefNet model and cache in memory."""
    global _model, _device
    if _model is not None:
        return _model, _device

    logger.info(f"Loading model {MODEL_NAME} on {DEVICE}")
    torch.set_float32_matmul_precision("high")

    _model = AutoModelForImageSegmentation.from_pretrained(
        MODEL_NAME, trust_remote_code=True
    )
    _device = DEVICE
    _model.to(_device)
    _model.eval()

    if _device == "cuda":
        _model.half()
        logger.info("Using FP16 precision on GPU")

    logger.info("Model loaded successfully")
    return _model, _device


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess image for BiRefNet inference."""
    transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(image).unsqueeze(0)
    if _device == "cuda":
        tensor = tensor.to(_device).half()
    else:
        tensor = tensor.to(_device)
    return tensor


def run_inference(input_tensor: torch.Tensor) -> torch.Tensor:
    """Run BiRefNet inference and return mask tensor."""
    if _device == "cuda":
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    else:
        autocast_ctx = torch.amp.autocast(device_type="cpu", dtype=torch.float32)

    with autocast_ctx, torch.no_grad():
        preds = _model(input_tensor)[-1]
        mask = preds.sigmoid()
        mask = mask.to(torch.float32).cpu()
    return mask


def apply_mask(original_image: Image.Image, mask_tensor: torch.Tensor) -> Image.Image:
    """Apply mask to image, creating transparent background."""
    mask = mask_tensor.squeeze()
    mask_pil = transforms.ToPILImage()(mask)
    mask_pil = mask_pil.resize(original_image.size, Image.Resampling.LANCZOS)
    mask_array = (np.array(mask_pil) * 255).astype(np.uint8)
    result = original_image.convert("RGBA")
    result.putalpha(Image.fromarray(mask_array))
    return result


def remove_background(image: Image.Image) -> Image.Image:
    """Full pipeline: preprocess -> infer -> apply mask."""
    if _model is None:
        load_model()
    input_tensor = preprocess_image(image)
    mask = run_inference(input_tensor)
    return apply_mask(image, mask)
