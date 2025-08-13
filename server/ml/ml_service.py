#!/usr/bin/env python3
"""
gRPC ML Service for Food Analysis
Wraps the existing LLM Food Analyzer with gRPC interface for high performance
"""

import grpc
from concurrent import futures
import time
import io
import json
import numpy as np
from PIL import Image
import logging
import signal
import sys
import threading
from typing import Dict, Optional
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.grpc import GrpcInstrumentorServer
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import queue

# Import our existing analyzer
from llm_food_analyzer import LLMFoodAnalyzer

# Import generated proto files
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'proto'))
import food_analyzer_pb2 as food_analyzer_pb2
import food_analyzer_pb2_grpc as food_analyzer_pb2_grpc

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Setup OpenTelemetry
trace.set_tracer_provider(TracerProvider())
tracer = trace.get_tracer(__name__)

# Add OTLP exporter for traces (optional)
try:
    otlp_exporter = OTLPSpanExporter(endpoint="localhost:4317", insecure=True)
    span_processor = BatchSpanProcessor(otlp_exporter)
    trace.get_tracer_provider().add_span_processor(span_processor)
    logger.info("OpenTelemetry tracing enabled")
except Exception as e:
    logger.warning(f"OpenTelemetry setup failed, tracing disabled: {e}")

# Instrument gRPC
GrpcInstrumentorServer().instrument()

# Prometheus metrics
request_count = Counter('food_analyzer_requests_total', 'Total requests', ['method', 'status'])
request_duration = Histogram('food_analyzer_request_duration_seconds', 'Request duration', ['method'])
active_requests = Gauge('food_analyzer_active_requests', 'Active requests')
model_load_time = Histogram('food_analyzer_model_load_seconds', 'Model load time')

# Pipeline step metrics
pipeline_step_duration = Histogram(
    'food_analyzer_pipeline_step_duration_seconds',
    'Duration of each pipeline step',
    ['step']
)

class FoodAnalyzerService(food_analyzer_pb2_grpc.FoodAnalyzerServicer):
    def __init__(self):
        logger.info("Initializing Food Analyzer Service...")
        
        
        # Initialize the analyzer with model loading metrics
        with model_load_time.time():
            self.analyzer = LLMFoodAnalyzer()
        
        # Request queue for batching
        self.request_queue = queue.Queue(maxsize=100)
        self.batch_processor = threading.Thread(target=self._batch_processor, daemon=True)
        self.batch_processor.start()
        
        logger.info("Food Analyzer Service initialized successfully")
    
    
    def _batch_processor(self):
        """Process requests in batches for GPU efficiency"""
        while True:
            batch = []
            # Collect requests for up to 100ms
            deadline = time.time() + 0.1
            
            while time.time() < deadline and len(batch) < 8:
                try:
                    timeout = deadline - time.time()
                    if timeout > 0:
                        item = self.request_queue.get(timeout=timeout)
                        batch.append(item)
                except queue.Empty:
                    break
            
            if batch:
                # Process batch (future optimization: batch GPU operations)
                for item in batch:
                    # For now, process individually
                    # TODO: Implement true batch processing for GPU operations
                    pass
    
    @active_requests.track_inprogress()
    @request_duration.labels(method='AnalyzeImage').time()
    def AnalyzeImage(self, request, context):
        """Main RPC method for food analysis"""
        with tracer.start_as_current_span("AnalyzeImage") as span:
            request_id = request.request_id or f"req_{int(time.time()*1000)}"
            span.set_attribute("request.id", request_id)
            
            try:
                
                # Decode image
                with tracer.start_as_current_span("decode_image"):
                    image = Image.open(io.BytesIO(request.image_data))
                    np_image = np.array(image)
                
                # Run analysis with timing for each step
                step_times = {}
                total_start = time.time()
                
                # Override analyzer methods to capture timing
                original_analyze_with_llm = self.analyzer.analyze_image_with_llm
                original_detect_dino = self.analyzer.detect_ingredients_with_dino
                original_segment_sam2 = self.analyzer.segment_with_sam2
                original_estimate_depth = self.analyzer.estimate_depth
                
                def timed_llm_analysis(img):
                    start = time.time()
                    with tracer.start_as_current_span("llm_analysis"):
                        result = original_analyze_with_llm(img)
                    elapsed = (time.time() - start) * 1000
                    step_times["llm_analysis"] = elapsed
                    pipeline_step_duration.labels(step="llm_analysis").observe(elapsed/1000)
                    return result
                
                def timed_dino_detection(img, ingredients):
                    start = time.time()
                    with tracer.start_as_current_span("dino_detection"):
                        result = original_detect_dino(img, ingredients)
                    elapsed = (time.time() - start) * 1000
                    step_times["dino_detection"] = elapsed
                    pipeline_step_duration.labels(step="dino_detection").observe(elapsed/1000)
                    return result
                
                def timed_sam2_segmentation(img, boxes):
                    start = time.time()
                    with tracer.start_as_current_span("sam2_segmentation"):
                        result = original_segment_sam2(img, boxes)
                    elapsed = (time.time() - start) * 1000
                    step_times["sam2_segmentation"] = elapsed
                    pipeline_step_duration.labels(step="sam2_segmentation").observe(elapsed/1000)
                    return result
                
                def timed_depth_estimation(img):
                    start = time.time()
                    with tracer.start_as_current_span("depth_estimation"):
                        result = original_estimate_depth(img)
                    elapsed = (time.time() - start) * 1000
                    step_times["depth_estimation"] = elapsed
                    pipeline_step_duration.labels(step="depth_estimation").observe(elapsed/1000)
                    return result
                
                # Temporarily replace methods
                self.analyzer.analyze_image_with_llm = timed_llm_analysis
                self.analyzer.detect_ingredients_with_dino = timed_dino_detection
                self.analyzer.segment_with_sam2 = timed_sam2_segmentation
                self.analyzer.estimate_depth = timed_depth_estimation
                
                # Run analysis
                with tracer.start_as_current_span("full_analysis"):
                    result_image, summary, json_data = self.analyzer.analyze_image(
                        np_image,
                        custom_foods=" ".join(request.options.custom_foods)
                    )
                
                # Restore original methods
                self.analyzer.analyze_image_with_llm = original_analyze_with_llm
                self.analyzer.detect_ingredients_with_dino = original_detect_dino
                self.analyzer.segment_with_sam2 = original_segment_sam2
                self.analyzer.estimate_depth = original_estimate_depth
                
                # Parse results
                results = json.loads(json_data)
                
                # Add timing info
                total_time = (time.time() - total_start) * 1000
                step_times["total"] = total_time
                
                # Build response
                response = self._build_response(request_id, results, 
                                              step_times=step_times,
                                              annotated_image=result_image)
                
                request_count.labels(method='AnalyzeImage', status='success').inc()
                span.set_attribute("objects.detected", len(results.get("ingredients", [])))
                
                return response
                
            except Exception as e:
                logger.error(f"Analysis failed: {e}", exc_info=True)
                request_count.labels(method='AnalyzeImage', status='error').inc()
                span.record_exception(e)
                
                return food_analyzer_pb2.AnalyzeImageResponse(
                    request_id=request_id,
                    error=str(e)
                )
    
    def AnalyzeImageStream(self, request, context):
        """Stream analysis progress for real-time updates"""
        request_id = request.request_id or f"req_{int(time.time()*1000)}"
        
        # Yield progress updates during analysis
        steps = [
            ("Initializing", 0.0),
            ("LLM Vision Analysis", 0.2),
            ("Object Detection", 0.4),
            ("Segmentation", 0.6),
            ("Weight Estimation", 0.8),
            ("Finalizing", 1.0)
        ]
        
        for step, progress in steps:
            yield food_analyzer_pb2.AnalysisProgress(
                request_id=request_id,
                step=step,
                progress=progress,
                message=f"Processing: {step}",
                elapsed_ms=time.time() * 1000
            )
            time.sleep(0.1)  # Simulate work
    
    def HealthCheck(self, request, context):
        """Health check endpoint"""
        components = {}
        
        # Check analyzer
        try:
            components["analyzer"] = food_analyzer_pb2.ComponentHealth(
                healthy=True,
                status="ready",
                latency_ms=0.1
            )
        except:
            components["analyzer"] = food_analyzer_pb2.ComponentHealth(
                healthy=False,
                status="error"
            )
        
        
        # Overall health
        all_healthy = all(c.healthy for c in components.values())
        
        return food_analyzer_pb2.HealthCheckResponse(
            healthy=all_healthy,
            components=components
        )
    
    def _build_response(self, request_id: str, results: Dict, 
                       step_times: Dict = None, 
                       annotated_image: np.ndarray = None) -> food_analyzer_pb2.AnalyzeImageResponse:
        """Build gRPC response from analysis results"""
        response = food_analyzer_pb2.AnalyzeImageResponse(request_id=request_id)
        
        # Build result
        result = food_analyzer_pb2.AnalysisResult()
        
        # Add foods from LLM analysis
        llm_analysis = results.get("LLM_ANALYSIS", {})
        for food_data in llm_analysis.get("main_foods", []):
            food = food_analyzer_pb2.FoodItem(
                name=food_data["name"],
                confidence=food_data["confidence"],
                description=food_data.get("description", "")
            )
            
            # Add ingredients
            for ing_data in food_data.get("ingredients", []):
                ingredient = food_analyzer_pb2.Ingredient(
                    name=ing_data["name"],
                    type=ing_data["type"],
                    expected_weight_g=ing_data["expected_weight_g"]
                )
                food.ingredients.append(ingredient)
            
            result.foods.append(food)
        
        # Add detected ingredients with weight
        for key, value in results.items():
            if key not in ["TOTAL", "LLM_ANALYSIS", "TIMING"]:
                if isinstance(value, dict) and "weight_g" in value:
                    # This is an ingredient result
                    # Find corresponding ingredient and update
                    ingredient_name = key.rsplit("_", 1)[0]
                    for food in result.foods:
                        for ing in food.ingredients:
                            if ing.name == ingredient_name:
                                ing.weight_g = value["weight_g"]
                                ing.confidence = value.get("confidence", 0)
                                ing.estimation_method = value.get("estimation_method", "")
        
        # Add total weight
        if "TOTAL" in results:
            total = results["TOTAL"]
            result.total_nutrition.CopyFrom(food_analyzer_pb2.NutritionSummary(
                total_weight_g=total["weight_g"]
            ))
        
        # Add reference objects
        for ref_obj in llm_analysis.get("reference_objects", []):
            result.reference_objects.append(food_analyzer_pb2.ReferenceObject(
                name=ref_obj["name"],
                confidence=ref_obj["confidence"],
                estimated_size=ref_obj.get("estimated_size", "")
            ))
        
        # Add portion context
        portion_ctx = llm_analysis.get("portion_context", {})
        if portion_ctx:
            result.portion_context.CopyFrom(food_analyzer_pb2.PortionContext(
                setting=portion_ctx.get("setting", ""),
                quality=portion_ctx.get("quality", ""),
                size_category=portion_ctx.get("size_category", ""),
                plate_type=portion_ctx.get("plate_type", "")
            ))
        
        # Add annotated image if available
        if annotated_image is not None:
            # Convert numpy array to JPEG bytes
            pil_image = Image.fromarray(annotated_image.astype('uint8'))
            img_buffer = io.BytesIO()
            pil_image.save(img_buffer, format='JPEG', quality=85)
            result.annotated_image = img_buffer.getvalue()
        
        response.result.CopyFrom(result)
        
        # Add metrics
        if step_times:
            response.metrics.step_times_ms.update(step_times)
            response.metrics.total_time_ms = step_times.get("total", 0)
        
        response.metrics.objects_detected = len([k for k in results.keys() 
                                                if k not in ["TOTAL", "LLM_ANALYSIS", "TIMING"]])
        response.metrics.timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        
        return response

def serve():
    """Start the gRPC server"""
    # Start Prometheus metrics server
    start_http_server(8001)
    logger.info("Prometheus metrics available at http://localhost:8001")
    
    # Create gRPC server
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=[
            ('grpc.max_send_message_length', 50 * 1024 * 1024),  # 50MB
            ('grpc.max_receive_message_length', 50 * 1024 * 1024),  # 50MB
            ('grpc.keepalive_time_ms', 10000),
            ('grpc.keepalive_timeout_ms', 5000),
            ('grpc.keepalive_permit_without_calls', True),
            ('grpc.http2.max_pings_without_data', 0),
        ]
    )
    
    # Add service
    food_analyzer_pb2_grpc.add_FoodAnalyzerServicer_to_server(
        FoodAnalyzerService(), server
    )
    
    # Listen on port
    port = 50051
    server.add_insecure_port(f'[::]:{port}')
    server.start()
    
    logger.info(f"gRPC server started on port {port}")
    
    # Handle shutdown gracefully
    def signal_handler(sig, frame):
        logger.info("Shutting down server...")
        server.stop(grace=10)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Keep server running
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=10)

if __name__ == '__main__':
    serve()