#!/usr/bin/env python3
"""
Batch Worker for processing queued food analysis jobs
Pulls jobs from Redis queue and processes them in batches for GPU efficiency
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
import base64
import io

import numpy as np
import redis
from PIL import Image
import grpc
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from llm_food_analyzer import LLMFoodAnalyzer
import food_analyzer_pb2 as pb
import food_analyzer_pb2_grpc as pb_grpc

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Prometheus metrics
jobs_processed = Counter('batch_worker_jobs_processed_total', 'Total jobs processed')
jobs_failed = Counter('batch_worker_jobs_failed_total', 'Total jobs failed')
batch_size_histogram = Histogram('batch_worker_batch_size', 'Batch sizes processed')
processing_time = Histogram('batch_worker_processing_time_seconds', 'Processing time per batch')
queue_depth = Gauge('batch_worker_queue_depth', 'Current queue depth', ['queue'])

# Redis queue names
QUEUE_PREMIUM = "food:queue:premium"
QUEUE_STANDARD = "food:queue:standard"
QUEUE_FREE = "food:queue:free"

# Job status
STATUS_QUEUED = "queued"
STATUS_PROCESSING = "processing"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

class BatchWorker:
    def __init__(self, 
                 redis_host: str = "localhost",
                 redis_port: int = 6379,
                 batch_size: int = 8,
                 batch_timeout: float = 1.0):
        """
        Initialize the batch worker
        
        Args:
            redis_host: Redis server host
            redis_port: Redis server port
            batch_size: Maximum batch size for GPU processing
            batch_timeout: Maximum time to wait for batch to fill
        """
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port,
            decode_responses=False  # We need binary data for images
        )
        
        # Adjust batch size for CPU if needed
        try:
            import torch
            if not torch.cuda.is_available():
                self.batch_size = min(batch_size, 2)  # Process max 2 at a time on CPU
                logger.info(f"CPU mode detected: Reduced batch size to {self.batch_size}")
            else:
                self.batch_size = batch_size
        except ImportError:
            self.batch_size = min(batch_size, 2)  # If torch not available, assume CPU
            logger.info(f"Torch not available: Reduced batch size to {self.batch_size}")
        
        self.batch_timeout = batch_timeout
        self.analyzer = None
        self.running = False
        
        # Test Redis connection
        try:
            self.redis_client.ping()
            logger.info(f"Connected to Redis at {redis_host}:{redis_port}")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    def initialize_ml_models(self):
        """Initialize ML models for processing"""
        logger.info("Initializing ML models...")
        self.analyzer = LLMFoodAnalyzer()
        logger.info("ML models initialized successfully")
    
    def get_next_job(self) -> Optional[Dict[str, Any]]:
        """
        Get the next job from the highest priority queue
        
        Returns:
            Job data or None if no jobs available
        """
        queues = [QUEUE_PREMIUM, QUEUE_STANDARD, QUEUE_FREE]
        
        for queue in queues:
            # Get job with lowest score (highest priority, oldest)
            result = self.redis_client.zpopmin(queue, 1)
            if result:
                job_id = result[0][0].decode('utf-8')
                
                # Get job data
                job_key = f"food:job:{job_id}"
                job_data = self.redis_client.get(job_key)
                
                if job_data:
                    job = json.loads(job_data)
                    
                    # Update status to processing
                    job['status'] = STATUS_PROCESSING
                    job['started_at'] = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                    job['progress'] = 10
                    
                    self.redis_client.set(job_key, json.dumps(job), ex=86400)
                    
                    # Publish status update
                    self.publish_status(job_id, STATUS_PROCESSING, 10)
                    
                    logger.debug(f"Retrieved job {job_id} from {queue}")
                    return job
        
        return None
    
    def get_batch(self) -> List[Dict[str, Any]]:
        """
        Get a batch of jobs for processing
        
        Returns:
            List of jobs (up to batch_size)
        """
        batch = []
        deadline = time.time() + self.batch_timeout
        
        while len(batch) < self.batch_size and time.time() < deadline:
            job = self.get_next_job()
            if job:
                batch.append(job)
            else:
                # No more jobs, wait a bit
                if len(batch) == 0:
                    time.sleep(0.1)
                else:
                    # We have some jobs, don't wait for full batch
                    break
        
        if batch:
            batch_size_histogram.observe(len(batch))
            logger.info(f"Retrieved batch of {len(batch)} jobs")
        
        return batch
    
    def process_batch(self, batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a batch of jobs using the ML pipeline
        
        Args:
            batch: List of jobs to process
            
        Returns:
            List of results
        """
        start_time = time.time()
        results = []
        
        try:
            # Process each job (TODO: implement true batch processing)
            for job in batch:
                try:
                    # Update progress
                    self.publish_status(job['id'], STATUS_PROCESSING, 30, "Analyzing image...")
                    
                    # Decode image
                    image_data = base64.b64decode(job['image_data'])
                    image = Image.open(io.BytesIO(image_data))
                    np_image = np.array(image)
                    
                    # Get options
                    options = job.get('options', {})
                    custom_foods_list = options.get('custom_foods', [])
                    if custom_foods_list is None:
                        custom_foods_list = []
                    custom_foods = " ".join(custom_foods_list) if custom_foods_list else ""
                    
                    # Analyze image
                    logger.info(f"Processing job {job['id']} with ML pipeline")
                    
                    # Update progress
                    self.publish_status(job['id'], STATUS_PROCESSING, 50, "Running ML models...")
                    
                    # Run analysis
                    result_image, summary, json_data = self.analyzer.analyze_image(
                        np_image,
                        custom_foods=custom_foods
                    )
                    
                    # Parse results
                    analysis_results = json.loads(json_data)
                    
                    # Convert annotated image to base64
                    if result_image is not None:
                        pil_image = Image.fromarray(result_image.astype('uint8'))
                        img_buffer = io.BytesIO()
                        pil_image.save(img_buffer, format='JPEG', quality=85)
                        annotated_image_b64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
                    else:
                        annotated_image_b64 = None
                    
                    # Build result
                    result = {
                        'job_id': job['id'],
                        'status': 'success',
                        'foods': analysis_results.get('LLM_ANALYSIS', {}).get('main_foods', []),
                        'ingredients': [k for k in analysis_results.keys() 
                                      if k not in ['TOTAL', 'LLM_ANALYSIS', 'TIMING']],
                        'total_weight': analysis_results.get('TOTAL', {}).get('weight_g', 0),
                        'annotated_image': annotated_image_b64,
                        'summary': summary,
                        'processing_time': time.time() - start_time,
                        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                    }
                    
                    results.append(result)
                    
                    # Update progress
                    self.publish_status(job['id'], STATUS_PROCESSING, 90, "Finalizing results...")
                    
                    jobs_processed.inc()
                    logger.info(f"Successfully processed job {job['id']}")
                    
                except Exception as e:
                    logger.error(f"Failed to process job {job.get('id', 'unknown')}: {e}", exc_info=True)
                    
                    result = {
                        'job_id': job.get('id', 'unknown'),
                        'status': 'error',
                        'error': str(e),
                        'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                    }
                    results.append(result)
                    jobs_failed.inc()
        
        except Exception as e:
            logger.error(f"Batch processing failed: {e}", exc_info=True)
            # Mark all jobs as failed
            for job in batch:
                results.append({
                    'job_id': job.get('id', 'unknown'),
                    'status': 'error',
                    'error': str(e),
                    'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                })
                jobs_failed.inc()
        
        processing_time.observe(time.time() - start_time)
        return results
    
    def store_results(self, results: List[Dict[str, Any]]):
        """
        Store processing results in Redis
        
        Args:
            results: List of processing results
        """
        for result in results:
            job_id = result['job_id']
            
            # Store result
            result_key = f"food:result:{job_id}"
            self.redis_client.set(result_key, json.dumps(result), ex=3600)  # 1 hour TTL
            
            # Update job status
            job_key = f"food:job:{job_id}"
            job_data = self.redis_client.get(job_key)
            
            if job_data:
                job = json.loads(job_data)
                
                if result['status'] == 'success':
                    job['status'] = STATUS_COMPLETED
                    job['progress'] = 100
                else:
                    job['status'] = STATUS_FAILED
                    job['error'] = result.get('error', 'Unknown error')
                
                job['completed_at'] = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
                job['result_id'] = job_id
                
                self.redis_client.set(job_key, json.dumps(job), ex=86400)  # 24 hour TTL
                
                # Publish final status
                self.publish_status(
                    job_id, 
                    job['status'], 
                    100 if job['status'] == STATUS_COMPLETED else 0,
                    job.get('error', '')
                )
            
            logger.info(f"Stored result for job {job_id}")
    
    def publish_status(self, job_id: str, status: str, progress: int, message: str = ""):
        """
        Publish job status update for WebSocket subscribers
        
        Args:
            job_id: Job ID
            status: Current status
            progress: Progress percentage
            message: Optional status message
        """
        update = {
            'job_id': job_id,
            'status': status,
            'progress': progress,
            'message': message,
            'timestamp': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
        }
        
        channel = f"job:status:{job_id}"
        self.redis_client.publish(channel, json.dumps(update))
        logger.debug(f"Published status update for job {job_id}: {status} ({progress}%)")
    
    def update_metrics(self):
        """Update Prometheus metrics"""
        try:
            # Update queue depths
            for queue in [QUEUE_PREMIUM, QUEUE_STANDARD, QUEUE_FREE]:
                depth = self.redis_client.zcard(queue)
                queue_name = queue.split(':')[-1]
                queue_depth.labels(queue=queue_name).set(depth)
        except Exception as e:
            logger.error(f"Failed to update metrics: {e}")
    
    async def run(self):
        """Main worker loop"""
        self.running = True
        logger.info("Batch worker started")
        
        # Initialize ML models
        self.initialize_ml_models()
        
        while self.running:
            try:
                # Update metrics
                self.update_metrics()
                
                # Get batch of jobs
                batch = self.get_batch()
                
                if batch:
                    logger.info(f"Processing batch of {len(batch)} jobs")
                    
                    # Process batch
                    results = self.process_batch(batch)
                    
                    # Store results
                    self.store_results(results)
                    
                    logger.info(f"Completed batch of {len(batch)} jobs")
                else:
                    # No jobs available, wait
                    await asyncio.sleep(1)
            
            except Exception as e:
                logger.error(f"Worker error: {e}", exc_info=True)
                await asyncio.sleep(5)  # Wait before retrying
    
    def stop(self):
        """Stop the worker"""
        logger.info("Stopping batch worker...")
        self.running = False


def signal_handler(signum, frame):
    """Handle shutdown signals"""
    logger.info(f"Received signal {signum}, shutting down...")
    if worker:
        worker.stop()
    sys.exit(0)


if __name__ == "__main__":
    # Start Prometheus metrics server
    start_http_server(8002)
    logger.info("Prometheus metrics available at http://localhost:8002")
    
    # Get configuration from environment
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", 6379))
    batch_size = int(os.getenv("BATCH_SIZE", 8))
    batch_timeout = float(os.getenv("BATCH_TIMEOUT", 1.0))
    
    # Create worker
    worker = BatchWorker(
        redis_host=redis_host,
        redis_port=redis_port,
        batch_size=batch_size,
        batch_timeout=batch_timeout
    )
    
    # Setup signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run worker
    try:
        asyncio.run(worker.run())
    except KeyboardInterrupt:
        logger.info("Worker interrupted by user")
        worker.stop()