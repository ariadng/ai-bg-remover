# BiRefNet Background Remover API

Production-ready background removal API using the [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) model from HuggingFace. Dockerized for easy deployment on CPU or GPU environments.

## Features

- High-quality background removal using BiRefNet (state-of-the-art model)
- REST API with FastAPI framework
- Multiple input methods: multipart file upload or base64 JSON
- Multiple output formats: WEBP (default) or PNG
- Optional output resizing with `max_size` parameter
- GPU acceleration with FP16 precision (automatic CPU fallback)
- Pre-downloaded model weights in Docker image (no runtime downloads)
- CORS enabled for web clients
- Non-root Docker user for security
- Health check endpoint for load balancers

## Project Structure

```
bg-remover/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application, routes, middleware
│   ├── model.py         # BiRefNet model loading & inference
│   └── utils.py         # Image processing utilities
├── Dockerfile           # CPU version (python:3.13-slim)
├── Dockerfile.gpu       # GPU version (nvidia/cuda:12.1)
├── docker-compose.yml   # Container orchestration
├── requirements.txt     # Python dependencies
├── CLAUDE.md            # Project specification
└── README.md            # This file
```

## Quick Start

### Local Development

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run server (model downloads on first run)
uvicorn app.main:app --host 0.0.0.0 --port 9001 --reload
```

### Docker (CPU)

```bash
# Build image (includes model download)
docker build -t birefnet-api .

# Run container
docker run -p 9001:9001 birefnet-api

# Run in background
docker run -d -p 9001:9001 --name birefnet birefnet-api
```

### Docker (GPU)

Requires NVIDIA Docker runtime installed.

```bash
# Build GPU image
docker build -f Dockerfile.gpu -t birefnet-api-gpu .

# Run with GPU access
docker run --gpus all -p 9001:9001 birefnet-api-gpu
```

### Docker Compose

```bash
# CPU version
docker compose up birefnet-cpu

# GPU version (requires nvidia-docker2)
docker compose --profile gpu up birefnet-gpu

# Run in background
docker compose up -d birefnet-cpu
```

## API Reference

### Base URL

```
http://localhost:9001
```

### Endpoints

#### Health Check

Check if the API is running and the model is loaded.

```
GET /health
```

**Response:**
```json
{"status": "healthy"}
```

**Example:**
```bash
curl http://localhost:9001/health
```

---

#### Remove Background

Remove the background from an image.

```
POST /remove-bg
```

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_format` | string | `webp` | Output format: `webp` or `png` |
| `max_size` | integer | none | Maximum dimension (width or height) for output |

**Request Body (Option 1 - Multipart Form):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | Yes | Image file (JPG, PNG, WEBP) |

**Request Body (Option 2 - JSON):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | string | Yes | Base64-encoded image (with or without data URI prefix) |

**Response:**
- Content-Type: `image/webp` or `image/png`
- Body: Binary image data with transparent background

**Examples:**

```bash
# File upload (multipart)
curl -X POST -F "image=@photo.jpg" \
  http://localhost:9001/remove-bg -o output.webp

# Base64 JSON
curl -X POST -H "Content-Type: application/json" \
  -d '{"image":"'$(base64 -i photo.jpg)'"}' \
  http://localhost:9001/remove-bg -o output.webp

# With data URI prefix (also supported)
curl -X POST -H "Content-Type: application/json" \
  -d '{"image":"data:image/jpeg;base64,'$(base64 -i photo.jpg)'"}' \
  http://localhost:9001/remove-bg -o output.webp

# PNG output format
curl -X POST -F "image=@photo.jpg" \
  "http://localhost:9001/remove-bg?output_format=png" -o output.png

# Resize output to max 800px
curl -X POST -F "image=@photo.jpg" \
  "http://localhost:9001/remove-bg?max_size=800" -o output.webp

# Combine options
curl -X POST -F "image=@photo.jpg" \
  "http://localhost:9001/remove-bg?output_format=png&max_size=1024" -o output.png
```

### Error Responses

| Status Code | Description |
|-------------|-------------|
| 400 | Invalid image, unsupported format, or missing image field |
| 413 | Image exceeds maximum size limit (default 10MB) |
| 500 | Internal server error (model inference failure) |

**Error Response Format:**
```json
{"detail": "Error message here"}
```

**Examples:**
```json
{"detail": "Invalid image file"}
{"detail": "Missing 'image' field in JSON body"}
{"detail": "Invalid JSON or base64 image"}
{"detail": "Provide image as multipart file or JSON with base64"}
{"detail": "Image exceeds size limit"}
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `ZhengPeng7/BiRefNet` | HuggingFace model name. Options: `ZhengPeng7/BiRefNet`, `ZhengPeng7/BiRefNet-matting`, etc. |
| `DEVICE` | Auto-detect | Force device: `cuda` or `cpu`. Auto-detects GPU if available. |
| `MAX_IMAGE_SIZE` | `10485760` | Maximum upload size in bytes (default: 10MB) |
| `PORT` | `9001` | Server port |
| `HF_HOME` | System default | HuggingFace cache directory for model weights |

**Example with custom environment:**
```bash
docker run -p 9001:9001 \
  -e MODEL_NAME=ZhengPeng7/BiRefNet-matting \
  -e MAX_IMAGE_SIZE=20971520 \
  birefnet-api
```

## Performance

### Inference Times (Approximate)

| Device | Resolution | Time |
|--------|------------|------|
| CPU (modern) | 1024x1024 | 15-20s |
| RTX 4000 Ada | 1024x1024 | ~100ms |
| L40S | 1024x1024 | ~50ms |

### Memory Usage

| Device | Memory |
|--------|--------|
| CPU | ~4GB RAM |
| GPU (FP16) | ~3.5GB VRAM |
| GPU (FP32) | ~4.8GB VRAM |

### Optimization Tips

1. **Use GPU for production** - CPU inference is slow (~15-20s per image)
2. **Use WEBP output** - Smaller file size than PNG with similar quality
3. **Use `max_size` parameter** - Resize large outputs to reduce transfer time
4. **Pre-warm the model** - First request after startup is slower due to model loading

## Deployment

### DigitalOcean GPU Droplet

1. **Create GPU Droplet**
   - Choose RTX 4000 Ada (16GB VRAM) or L40S (48GB VRAM)
   - Select Ubuntu 22.04 with NVIDIA drivers pre-installed

2. **Install Docker with NVIDIA runtime:**
```bash
# Install Docker
curl -fsSL https://get.docker.com | sh

# Add NVIDIA Docker repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  tee /etc/apt/sources.list.d/nvidia-docker.list

# Install nvidia-docker2
apt-get update && apt-get install -y nvidia-docker2

# Restart Docker
systemctl restart docker

# Verify GPU access
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi
```

3. **Deploy the API:**
```bash
# Clone repository
git clone <your-repo>
cd bg-remover

# Build and run
docker compose --profile gpu up -d birefnet-gpu

# Check logs
docker compose logs -f birefnet-gpu
```

4. **Verify deployment:**
```bash
curl http://localhost:9001/health
```

### AWS EC2 (GPU)

1. Launch a `g4dn.xlarge` or `p3.2xlarge` instance with Deep Learning AMI
2. Follow the Docker installation steps above
3. Deploy using Docker Compose

### Generic VPS (CPU)

For CPU-only deployment on any VPS:

```bash
# Clone and deploy
git clone <your-repo>
cd bg-remover
docker compose up -d birefnet-cpu
```

### Reverse Proxy (Nginx)

Example Nginx configuration for production:

```nginx
server {
    listen 80;
    server_name api.example.com;

    client_max_body_size 20M;

    location / {
        proxy_pass http://localhost:9001;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 60s;
    }
}
```

### SSL with Certbot

```bash
apt install certbot python3-certbot-nginx
certbot --nginx -d api.example.com
```

## Troubleshooting

### Common Issues

**1. Model download fails during Docker build**
```
Error: Connection timeout downloading model
```
Solution: Check internet connection. The model (~1GB) requires stable internet during build.

**2. Out of memory error**
```
RuntimeError: CUDA out of memory
```
Solution: Ensure your GPU has at least 4GB VRAM. Try CPU mode if GPU memory is insufficient.

**3. Permission denied in Docker**
```
PermissionError: [Errno 13] Permission denied
```
Solution: Ensure you're using the latest Dockerfile with correct permissions.

**4. Slow inference on CPU**
This is expected. CPU inference takes 15-20 seconds per image. Use GPU for production.

**5. CORS errors from browser**
CORS is enabled by default for all origins. Check your request headers if issues persist.

### Debug Mode

Run with debug logging:

```bash
docker run -p 9001:9001 -e LOG_LEVEL=DEBUG birefnet-api
```

### Health Check Script

```bash
#!/bin/bash
response=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:9001/health)
if [ "$response" = "200" ]; then
    echo "API is healthy"
    exit 0
else
    echo "API is unhealthy (status: $response)"
    exit 1
fi
```

## Supported Image Formats

### Input
- JPEG/JPG
- PNG
- WEBP

### Output
- WEBP (default, lossy compression, smaller file size)
- PNG (lossless, larger file size, best for further editing)

## Model Information

This API uses [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (Bilateral Reference Network), a state-of-the-art model for high-resolution dichotomous image segmentation.

- **Model**: ZhengPeng7/BiRefNet
- **License**: MIT
- **Input Resolution**: 1024x1024 (images are resized internally)
- **Output**: Original resolution with alpha channel

## License

MIT

## Credits

- [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) by Zheng Peng
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [FastAPI](https://fastapi.tiangolo.com/)
