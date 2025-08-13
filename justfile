# Justfile for Ortho-Foodie
# https://github.com/casey/just

# Default recipe to display help
default:
    @just --list

# Load environment variables from .env if it exists
set dotenv-load := true

# Allow positional arguments
set positional-arguments := true

# Colors for output
RED := "\\033[0;31m"
GREEN := "\\033[0;32m"
YELLOW := "\\033[1;33m"
BLUE := "\\033[0;34m"
RESET := "\\033[0m"

# ==============================================================================
# 🚀 Quick Start Commands
# ==============================================================================

# Start all services (Redis, ML Service, API Server, and Worker)
start: start-redis start-ml start-api start-worker
    @echo "{{GREEN}}✅ All services started successfully!{{RESET}}"
    @echo ""
    @echo "Services running at:"
    @echo "  • API Server:    http://localhost:8090"
    @echo "  • ML Service:    grpc://localhost:50051"
    @echo "  • Redis:         redis://localhost:6379"
    @echo "  • Metrics:       http://localhost:8001 (ML), :8002 (Worker)"
    @echo ""
    @echo "Test with: just test"

# Stop all services
stop: stop-worker stop-api stop-ml stop-redis
    @echo "{{RED}}🛑 All services stopped{{RESET}}"

# Restart all services
restart: stop start
    @echo "{{GREEN}}🔄 All services restarted{{RESET}}"

# Show status of all services
status:
    @echo "{{BLUE}}📊 Service Status{{RESET}}"
    @echo "=================="
    @echo ""
    @echo "Redis:"
    @if redis-cli ping > /dev/null 2>&1; then \
        echo "  {{GREEN}}✓ Running{{RESET}}"; \
    else \
        echo "  {{RED}}✗ Stopped{{RESET}}"; \
    fi
    @echo ""
    @echo "ML Service:"
    @if lsof -i:50051 > /dev/null 2>&1; then \
        echo "  {{GREEN}}✓ Running on port 50051{{RESET}}"; \
    else \
        echo "  {{RED}}✗ Stopped{{RESET}}"; \
    fi
    @echo ""
    @echo "API Server:"
    @if curl -s http://localhost:8090/health > /dev/null 2>&1; then \
        echo "  {{GREEN}}✓ Running on port 8090{{RESET}}"; \
    else \
        echo "  {{RED}}✗ Stopped{{RESET}}"; \
    fi
    @echo ""
    @echo "Batch Worker:"
    @if pgrep -f "batch_worker.py" > /dev/null 2>&1; then \
        echo "  {{GREEN}}✓ Running{{RESET}}"; \
    else \
        echo "  {{RED}}✗ Stopped{{RESET}}"; \
    fi
    @echo ""
    @echo "Queue Depth:"
    @if redis-cli ping > /dev/null 2>&1; then \
        echo "  Premium:  $(redis-cli zcard food:queue:premium 2>/dev/null || echo 0) jobs"; \
        echo "  Standard: $(redis-cli zcard food:queue:standard 2>/dev/null || echo 0) jobs"; \
        echo "  Free:     $(redis-cli zcard food:queue:free 2>/dev/null || echo 0) jobs"; \
    else \
        echo "  {{YELLOW}}Redis not running{{RESET}}"; \
    fi

# ==============================================================================
# 🔧 Individual Service Commands
# ==============================================================================

# Start Redis
start-redis:
    @echo "{{BLUE}}Starting Redis...{{RESET}}"
    @if redis-cli ping > /dev/null 2>&1; then \
        echo "  {{YELLOW}}Redis already running{{RESET}}"; \
    else \
        redis-server --daemonize yes --dir /tmp --maxmemory 2gb --maxmemory-policy allkeys-lru; \
        sleep 1; \
        if redis-cli ping > /dev/null 2>&1; then \
            echo "  {{GREEN}}✓ Redis started on port 6379{{RESET}}"; \
        else \
            echo "  {{RED}}✗ Failed to start Redis{{RESET}}"; \
            exit 1; \
        fi \
    fi

# Stop Redis
stop-redis:
    @echo "{{RED}}Stopping Redis...{{RESET}}"
    @redis-cli shutdown 2>/dev/null || true
    @echo "  {{GREEN}}✓ Redis stopped{{RESET}}"

# Start ML Service
start-ml:
    @echo "{{BLUE}}Starting ML Service...{{RESET}}"
    @if lsof -i:50051 > /dev/null 2>&1; then \
        echo "  {{YELLOW}}ML Service already running{{RESET}}"; \
    else \
        cd server/ml && \
        if [ -d "../../venv" ]; then \
            . ../../venv/bin/activate && python ml_service.py > ../../logs/ml_service.log 2>&1 & \
        else \
            python ml_service.py > ../../logs/ml_service.log 2>&1 & \
        fi; \
        echo "  {{YELLOW}}Waiting for ML models to load...{{RESET}}"; \
        sleep 5; \
        if lsof -i:50051 > /dev/null 2>&1; then \
            echo "  {{GREEN}}✓ ML Service started on port 50051{{RESET}}"; \
        else \
            echo "  {{RED}}✗ Failed to start ML Service (check logs/ml_service.log){{RESET}}"; \
        fi \
    fi

# Stop ML Service
stop-ml:
    @echo "{{RED}}Stopping ML Service...{{RESET}}"
    @pkill -f "ml_service.py" 2>/dev/null || true
    @echo "  {{GREEN}}✓ ML Service stopped{{RESET}}"

# Start API Server
start-api:
    @echo "{{BLUE}}Starting API Server...{{RESET}}"
    @if lsof -i:8090 > /dev/null 2>&1; then \
        echo "  {{YELLOW}}API Server already running{{RESET}}"; \
    else \
        cd server/api && \
        export ML_SERVICE_ADDR=localhost:50051 && \
        export REDIS_ADDR=localhost:6379 && \
        export API_ADDR=:8090 && \
        go run *.go > ../../logs/api_server.log 2>&1 & \
        sleep 2; \
        if curl -s http://localhost:8090/health > /dev/null 2>&1; then \
            echo "  {{GREEN}}✓ API Server started on port 8090{{RESET}}"; \
        else \
            echo "  {{RED}}✗ Failed to start API Server (check logs/api_server.log){{RESET}}"; \
        fi \
    fi

# Stop API Server
stop-api:
    @echo "{{RED}}Stopping API Server...{{RESET}}"
    @pkill -f "api_server" 2>/dev/null || true
    @echo "  {{GREEN}}✓ API Server stopped{{RESET}}"

# Start Batch Worker
start-worker:
    @echo "{{BLUE}}Starting Batch Worker...{{RESET}}"
    @if pgrep -f "batch_worker.py" > /dev/null 2>&1; then \
        echo "  {{YELLOW}}Batch Worker already running{{RESET}}"; \
    else \
        cd server/ml && \
        export REDIS_HOST=localhost && \
        export REDIS_PORT=6379 && \
        export BATCH_SIZE=8 && \
        if [ -d "../../venv" ]; then \
            . ../../venv/bin/activate && python batch_worker.py > ../../logs/batch_worker.log 2>&1 & \
        else \
            python batch_worker.py > ../../logs/batch_worker.log 2>&1 & \
        fi; \
        sleep 2; \
        if pgrep -f "batch_worker.py" > /dev/null 2>&1; then \
            echo "  {{GREEN}}✓ Batch Worker started{{RESET}}"; \
        else \
            echo "  {{RED}}✗ Failed to start Batch Worker (check logs/batch_worker.log){{RESET}}"; \
        fi \
    fi

# Stop Batch Worker
stop-worker:
    @echo "{{RED}}Stopping Batch Worker...{{RESET}}"
    @pkill -f "batch_worker.py" 2>/dev/null || true
    @echo "  {{GREEN}}✓ Batch Worker stopped{{RESET}}"

# ==============================================================================
# 🐳 Docker Commands
# ==============================================================================

# Start all services with Docker Compose
docker-up:
    @echo "{{BLUE}}Starting services with Docker Compose...{{RESET}}"
    docker-compose up -d
    @echo "{{GREEN}}✓ Docker services started{{RESET}}"

# Stop Docker services
docker-down:
    @echo "{{RED}}Stopping Docker services...{{RESET}}"
    docker-compose down
    @echo "{{GREEN}}✓ Docker services stopped{{RESET}}"

# View Docker logs
docker-logs service="":
    @if [ "{{service}}" = "" ]; then \
        docker-compose logs -f; \
    else \
        docker-compose logs -f {{service}}; \
    fi

# Rebuild Docker images
docker-build:
    @echo "{{BLUE}}Building Docker images...{{RESET}}"
    docker-compose build
    @echo "{{GREEN}}✓ Docker images built{{RESET}}"

# ==============================================================================
# 📊 Monitoring & Logs
# ==============================================================================

# Show logs for all services
logs:
    @echo "{{BLUE}}📜 Recent Logs{{RESET}}"
    @echo "=============="
    @echo ""
    @echo "{{YELLOW}}API Server:{{RESET}}"
    @tail -n 10 logs/api_server.log 2>/dev/null || echo "  No logs yet"
    @echo ""
    @echo "{{YELLOW}}ML Service:{{RESET}}"
    @tail -n 10 logs/ml_service.log 2>/dev/null || echo "  No logs yet"
    @echo ""
    @echo "{{YELLOW}}Batch Worker:{{RESET}}"
    @tail -n 10 logs/batch_worker.log 2>/dev/null || echo "  No logs yet"

# Follow logs for a specific service
tail service:
    @if [ "{{service}}" = "api" ]; then \
        tail -f logs/api_server.log; \
    elif [ "{{service}}" = "ml" ]; then \
        tail -f logs/ml_service.log; \
    elif [ "{{service}}" = "worker" ]; then \
        tail -f logs/batch_worker.log; \
    else \
        echo "{{RED}}Unknown service: {{service}}{{RESET}}"; \
        echo "Available: api, ml, worker"; \
    fi

# Clear all log files
clear-logs:
    @echo "{{YELLOW}}Clearing log files...{{RESET}}"
    @rm -f logs/*.log
    @echo "{{GREEN}}✓ Logs cleared{{RESET}}"

# Show queue statistics
queue-stats:
    @echo "{{BLUE}}📊 Queue Statistics{{RESET}}"
    @echo "==================="
    @curl -s http://localhost:8090/api/v1/queue/stats 2>/dev/null | python -m json.tool || echo "{{RED}}API Server not running{{RESET}}"

# ==============================================================================
# 🧪 Testing Commands
# ==============================================================================

# Run basic health check
health:
    @echo "{{BLUE}}🏥 Health Check{{RESET}}"
    @echo "==============="
    @curl -s http://localhost:8090/health | python -m json.tool || echo "{{RED}}API Server not responding{{RESET}}"

# Test the queue system with a sample image
test:
    @echo "{{BLUE}}🧪 Testing Queue System{{RESET}}"
    @./test_queue.sh

# Submit a test job to the queue
test-async:
    @echo "{{BLUE}}Submitting async job...{{RESET}}"
    @curl -s -X POST http://localhost:8090/api/v1/analyze/async \
        -F "image=@test_images/veggie_burger.jpg" \
        -H "X-User-Tier: standard" | python -m json.tool

# Test synchronous endpoint (old behavior)
test-sync:
    @echo "{{BLUE}}Testing synchronous endpoint...{{RESET}}"
    @time curl -s -X POST http://localhost:8090/api/v1/analyze \
        -F "image=@test_images/veggie_burger.jpg" | python -m json.tool | head -20

# Load test with multiple concurrent requests
load-test count="10":
    @echo "{{BLUE}}Running load test with {{count}} requests...{{RESET}}"
    @for i in $(seq 1 {{count}}); do \
        (curl -s -X POST http://localhost:8090/api/v1/analyze/async \
            -F "image=@test_images/veggie_burger.jpg" \
            -H "X-User-Tier: free" > /dev/null && echo "  ✓ Request $$i submitted") & \
    done; \
    wait
    @echo "{{GREEN}}✓ All requests submitted{{RESET}}"
    @echo ""
    @just queue-stats

# ==============================================================================
# 🛠️ Development Commands
# ==============================================================================

# Install Python dependencies
install-python:
    @echo "{{BLUE}}Installing Python dependencies...{{RESET}}"
    @cd server/ml && pip install -r requirements.txt
    @echo "{{GREEN}}✓ Python dependencies installed{{RESET}}"

# Install Go dependencies
install-go:
    @echo "{{BLUE}}Installing Go dependencies...{{RESET}}"
    @cd server/api && go mod download
    @echo "{{GREEN}}✓ Go dependencies installed{{RESET}}"

# Run go mod tidy
tidy:
    @echo "{{BLUE}}Running go mod tidy...{{RESET}}"
    @cd server/api && go mod tidy
    @echo "{{GREEN}}✓ Go modules tidied{{RESET}}"

# Format Go code
fmt:
    @echo "{{BLUE}}Formatting Go code...{{RESET}}"
    @cd server/api && go fmt ./...
    @echo "{{GREEN}}✓ Go code formatted{{RESET}}"

# Run linters
lint:
    @echo "{{BLUE}}Running linters...{{RESET}}"
    @cd server/api && golangci-lint run || true
    @cd server/ml && pylint *.py || true
    @echo "{{GREEN}}✓ Linting complete{{RESET}}"

# ==============================================================================
# 🧹 Cleanup Commands
# ==============================================================================

# Clean up everything (stop services, clear Redis, remove logs)
clean: stop
    @echo "{{YELLOW}}Cleaning up...{{RESET}}"
    @redis-cli FLUSHALL 2>/dev/null || true
    @rm -f logs/*.log
    @rm -rf __pycache__ server/ml/__pycache__
    @echo "{{GREEN}}✓ Cleanup complete{{RESET}}"

# Remove all Docker volumes and containers
docker-clean:
    @echo "{{YELLOW}}Cleaning Docker resources...{{RESET}}"
    docker-compose down -v
    docker system prune -f
    @echo "{{GREEN}}✓ Docker cleanup complete{{RESET}}"

# ==============================================================================
# 📚 Help & Info
# ==============================================================================

# Show available commands with descriptions
help:
    @echo "{{BLUE}}Ortho-Foodie Command Reference{{RESET}}"
    @echo "=============================="
    @echo ""
    @echo "{{GREEN}}Quick Start:{{RESET}}"
    @echo "  just start         - Start all services"
    @echo "  just stop          - Stop all services"
    @echo "  just restart       - Restart all services"
    @echo "  just status        - Show service status"
    @echo ""
    @echo "{{GREEN}}Individual Services:{{RESET}}"
    @echo "  just start-redis   - Start Redis"
    @echo "  just start-ml      - Start ML Service"
    @echo "  just start-api     - Start API Server"
    @echo "  just start-worker  - Start Batch Worker"
    @echo ""
    @echo "{{GREEN}}Testing:{{RESET}}"
    @echo "  just test          - Run queue system test"
    @echo "  just test-async    - Submit async job"
    @echo "  just test-sync     - Test sync endpoint"
    @echo "  just load-test N   - Submit N concurrent requests"
    @echo ""
    @echo "{{GREEN}}Monitoring:{{RESET}}"
    @echo "  just logs          - Show recent logs"
    @echo "  just tail SERVICE  - Follow logs (api/ml/worker)"
    @echo "  just queue-stats   - Show queue statistics"
    @echo "  just health        - Health check"
    @echo ""
    @echo "{{GREEN}}Docker:{{RESET}}"
    @echo "  just docker-up     - Start with Docker Compose"
    @echo "  just docker-down   - Stop Docker services"
    @echo "  just docker-logs   - View Docker logs"
    @echo ""
    @echo "Run 'just --list' for all available commands"

# Show system info
info:
    @echo "{{BLUE}}System Information{{RESET}}"
    @echo "=================="
    @echo "Python: $(python --version 2>&1)"
    @echo "Go:     $(go version)"
    @echo "Redis:  $(redis-server --version | head -1)"
    @echo ""
    @echo "{{BLUE}}Service URLs:{{RESET}}"
    @echo "API Server:    http://localhost:8090"
    @echo "Health:        http://localhost:8090/health"
    @echo "Metrics (ML):  http://localhost:8001/metrics"
    @echo "Metrics (API): http://localhost:8081/metrics"
    @echo "Queue Stats:   http://localhost:8090/api/v1/queue/stats"
    @echo ""
    @echo "{{BLUE}}API Endpoints:{{RESET}}"
    @echo "POST /api/v1/analyze         - Sync analysis (legacy)"
    @echo "POST /api/v1/analyze/async   - Async analysis (new)"
    @echo "GET  /api/v1/status/{jobId}  - Check job status"
    @echo "GET  /api/v1/queue/stats     - Queue statistics"
    @echo "WS   /api/v1/ws/{jobId}      - WebSocket updates"