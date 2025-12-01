# Claude Code Prompt: BiRefNet Background Remover API

Build a production-ready background removal API using BiRefNet model, Dockerized for deployment on DigitalOcean GPU Droplet. But main usage will be for CPU VPS.

## Requirements

### Core Functionality
- REST API endpoint `POST /remove-bg` that accepts image uploads
- Returns PNG with transparent background
- Support for multiple image formats (JPG, PNG, WEBP)
- Health check endpoint `GET /health`

### Model
- Use `ZhengPeng7/BiRefNet` from HuggingFace (MIT license)
- Load model once at startup, keep in memory
- Use GPU if available, fallback to CPU
- Input resolution: 1024x1024 (resize internally, output original size)

### Tech Stack
- **Framework:** FastAPI
- **Server:** Uvicorn
- **Model loading:** `transformers.AutoModelForImageSegmentation`
- **Image processing:** Pillow, torchvision

### API Specification

```
POST /remove-bg
Content-Type: JSON
Body: image file in base64

Response: WEBP image with transparent background (or PNG)
Content-Type: image/webp (or png)
```

Optional query parameters:
- `output_format`: webp (default), or png
- `max_size`: maximum output dimension (optional, for resizing)

### Docker Requirements
- Base image: `python:3.13-slim`
- For GPU: use `nvidia/cuda:12.1-runtime-ubuntu22.04` base
- Multi-stage build to reduce image size
- Pre-download model weights during build (not at runtime)
- Expose port 9001
- Non-root user for security

### Project Structure
```
birefnet-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app
│   ├── model.py         # BiRefNet model loading & inference
│   └── utils.py         # Image processing utilities
├── Dockerfile
├── Dockerfile.gpu       # GPU version
├── docker-compose.yml
├── requirements.txt
└── README.md
```

### Error Handling
- Return 400 for invalid image uploads
- Return 413 for images exceeding size limit (default 10MB)
- Return 500 with error message for processing failures
- Proper logging throughout

### Performance Considerations
- Use `torch.no_grad()` for inference
- Use FP16 (half precision) on GPU
- Implement request timeout (30 seconds default)
- Add CORS middleware for web clients

### Environment Variables
```
MODEL_NAME=ZhengPeng7/BiRefNet    # or BiRefNet-matting, etc.
MAX_IMAGE_SIZE=10485760           # 10MB in bytes
DEVICE=cuda                       # or cpu
PORT=9001
```

### README Should Include
- Local development setup
- Docker build & run commands
- API usage examples with curl
- DigitalOcean GPU Droplet deployment steps
- Environment variable documentation

## Deployment Notes

For DigitalOcean GPU Droplet (RTX 4000 Ada or L40S):
- Use the GPU Dockerfile
- Model inference should be <500ms per image
- Consider adding rate limiting for production

## Example Usage

```bash
# Build
docker build -t birefnet-api .

# Run (CPU)
docker run -p 9001:9001 birefnet-api

# Run (GPU)
docker run --gpus all -p 9001:9001 birefnet-api

# Test
curl -X POST -F "image=@photo.jpg" http://localhost:9001/remove-bg -o output.png
```

