# Ortho Foodie - AI-Powered Food Analysis System

An advanced food analysis system that uses computer vision and AI to detect, segment, and analyze food items in images. Built with a high-performance async queue architecture for scalable deployment.

## 🚀 Features

- **Food Detection & Segmentation**: Uses SAM2 (Segment Anything Model 2) and Grounding DINO for precise food identification
- **Nutritional Analysis**: AI-powered nutritional estimation using GPT-4 Vision
- **Weight Estimation**: Advanced weight estimation using segmentation masks and depth analysis
- **Async Queue Architecture**: Non-blocking API with priority-based job processing
- **Scalable Deployment**: Containerized solution optimized for both GPU and CPU environments
- **Real-time Updates**: WebSocket support for live job status updates

## 🏗️ Architecture

```
Client → Go API Server → Redis Queue → Python Batch Worker → Redis (results)
            ↑                                                      ↓
            └────────────── Poll for results ←────────────────────┘
```

### Key Components

- **Go API Server**: Lightweight, high-performance API gateway
- **Redis Queue**: Priority-based job queue (Premium/Standard/Free tiers)
- **Python Batch Worker**: ML model inference with batch processing
- **All-in-One Container**: Single Docker container with all services

## 🛠️ Quick Start

### Prerequisites

- Docker
- OpenAI API Key (for GPT-4 Vision)

### Local Development

1. Clone the repository:
```bash
git clone https://github.com/grouplabs/ortho-foodie.git
cd ortho-foodie
```

2. Set up environment:
```bash
cp .env.azure.template .env
# Edit .env and add your OPENAI_API_KEY
```

3. Build and run with Docker:
```bash
docker build -f Dockerfile.aio -t ortho-foodie .
docker run -p 8090:8090 -e OPENAI_API_KEY=$OPENAI_API_KEY ortho-foodie
```

4. Test the API:
```bash
# Check queue status
curl http://localhost:8090/api/v1/queue/stats

# Submit an image for analysis
./test_queue.sh
```

## 🚢 Azure Deployment

### Deploy to Azure Container Instances

1. Install Azure CLI and login:
```bash
az login
```

2. Run the deployment script:
```bash
./deploy-final.sh
```

This will:
- Create an Azure Resource Group
- Set up Azure Container Registry
- Build and push the container
- Deploy to Azure Container Instances

### Manual Deployment

```bash
# Build for x86_64 (required for Azure)
docker buildx build --platform linux/amd64 -f Dockerfile.aio -t ortho-foodie .

# Push to your registry
docker tag ortho-foodie <your-registry>/ortho-foodie:latest
docker push <your-registry>/ortho-foodie:latest

# Deploy to cloud platform of choice
```

## 📡 API Endpoints

### Submit Analysis Job
```http
POST /api/v1/analyze/async
Content-Type: multipart/form-data

image: <file>
user_tier: premium|standard|free (optional)
```

Response:
```json
{
  "job_id": "uuid",
  "status": "queued",
  "queue_position": 1
}
```

### Check Job Status
```http
GET /api/v1/status/{job_id}
```

Response:
```json
{
  "job_id": "uuid",
  "status": "completed",
  "progress": 100,
  "result": {
    "annotated_image": "base64...",
    "analysis": {
      "items": [...],
      "total_calories": 450,
      "total_weight": 300
    }
  }
}
```

### Queue Statistics
```http
GET /api/v1/queue/stats
```

## 🔧 Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your OpenAI API key (required)
- `BATCH_SIZE`: Number of images to process in batch (default: 4 for GPU, 1 for CPU)
- `REDIS_HOST`: Redis server host (default: localhost)
- `REDIS_PORT`: Redis server port (default: 6379)
- `OMP_NUM_THREADS`: CPU thread optimization (default: 4)

### Priority Tiers

- **Premium**: Priority 0 (highest)
- **Standard**: Priority 5
- **Free**: Priority 10 (lowest)

## 🏎️ Performance Optimizations

- **Async Processing**: Non-blocking API responses with job queue
- **Batch Processing**: Process multiple images simultaneously
- **CPU Optimization**: Automatic detection and optimization for CPU-only environments
- **Model Caching**: Models loaded once at startup
- **Efficient Serialization**: RFC3339 time format for cross-language compatibility

## 📊 Performance Metrics

- **Original Architecture**: 25.5s blocking request on M1 Pro
- **New Architecture**: 
  - ~200ms to receive job ID
  - Background processing with concurrent job handling
  - Horizontally scalable

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [SAM2](https://github.com/facebookresearch/segment-anything-2) by Meta AI
- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) by IDEA Research
- [OpenAI GPT-4 Vision](https://openai.com/gpt-4) for nutritional analysis

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

Built with ❤️ by [Group Labs](https://grouplabs.ca)