package main

import (
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gofiber/fiber/v2"
	"github.com/gofiber/fiber/v2/middleware/adaptor"
	"github.com/gofiber/fiber/v2/middleware/compress"
	"github.com/gofiber/fiber/v2/middleware/cors"
	fiberlogger "github.com/gofiber/fiber/v2/middleware/logger"
	"github.com/gofiber/fiber/v2/middleware/recover"
	"github.com/gofiber/fiber/v2/middleware/requestid"
	"github.com/gofiber/websocket/v2"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/sirupsen/logrus"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.17.0"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	pb "github.com/grouplabs/ortho-foodie/server/proto/foodanalyzer"
)

var (
	// Prometheus metrics
	httpRequestDuration = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Name: "http_request_duration_seconds",
			Help: "Duration of HTTP requests",
		},
		[]string{"method", "route", "status"},
	)
	httpRequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Name: "http_requests_total",
			Help: "Total number of HTTP requests",
		},
		[]string{"method", "route", "status"},
	)
	activeConnections = prometheus.NewGauge(
		prometheus.GaugeOpts{
			Name: "active_connections",
			Help: "Number of active connections",
		},
	)
	grpcErrors = prometheus.NewCounter(
		prometheus.CounterOpts{
			Name: "grpc_errors_total",
			Help: "Total number of gRPC errors",
		},
	)
)

func init() {
	// Register Prometheus metrics
	prometheus.MustRegister(httpRequestDuration)
	prometheus.MustRegister(httpRequestsTotal)
	prometheus.MustRegister(activeConnections)
	prometheus.MustRegister(grpcErrors)
}

type Server struct {
	app          *fiber.App
	grpcClient   pb.FoodAnalyzerClient
	queueManager *QueueManager
	tracer       trace.Tracer
	logger       *logrus.Logger
}

type AnalyzeRequest struct {
	DetailedBreakdown bool     `json:"detailed_breakdown"`
	CustomFoods       []string `json:"custom_foods"`
	ConfidenceThreshold float32 `json:"confidence_threshold"`
}

type AnalyzeResponse struct {
	RequestID string                 `json:"request_id"`
	Foods     []FoodItem            `json:"foods"`
	Weight    WeightSummary         `json:"weight"`
	Metrics   map[string]float32    `json:"metrics"`
	Image     string                `json:"annotated_image,omitempty"`
	Error     string                `json:"error,omitempty"`
}

type FoodItem struct {
	Name        string       `json:"name"`
	Confidence  float32      `json:"confidence"`
	Description string       `json:"description"`
	Ingredients []Ingredient `json:"ingredients"`
}

type Ingredient struct {
	Name       string       `json:"name"`
	Type       string       `json:"type"`
	WeightG    float32      `json:"weight_g"`
	Confidence float32      `json:"confidence"`
	Method     string       `json:"estimation_method"`
}


type WeightSummary struct {
	TotalWeightG  float32 `json:"total_weight_g"`
}

func NewServer() (*Server, error) {
	// Initialize logger
	logger := logrus.New()
	logger.SetFormatter(&logrus.JSONFormatter{})
	logger.SetLevel(logrus.InfoLevel)

	// Initialize OpenTelemetry
	ctx := context.Background()
	exp, err := otlptrace.New(ctx, otlptracegrpc.NewClient(
		otlptracegrpc.WithInsecure(),
		otlptracegrpc.WithEndpoint("localhost:4317"),
	))
	if err != nil {
		return nil, fmt.Errorf("failed to create trace exporter: %w", err)
	}

	tp := sdktrace.NewTracerProvider(
		sdktrace.WithBatcher(exp),
		sdktrace.WithResource(resource.NewWithAttributes(
			semconv.SchemaURL,
			semconv.ServiceNameKey.String("food-analyzer-api"),
		)),
	)
	otel.SetTracerProvider(tp)
	tracer := otel.Tracer("food-analyzer-api")

	// Initialize gRPC client
	mlServiceAddr := os.Getenv("ML_SERVICE_ADDR")
	if mlServiceAddr == "" {
		mlServiceAddr = "localhost:50051"
	}
	
	conn, err := grpc.Dial(
		mlServiceAddr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithUnaryInterceptor(otelgrpc.UnaryClientInterceptor()),
		grpc.WithStreamInterceptor(otelgrpc.StreamClientInterceptor()),
	)
	if err != nil {
		return nil, fmt.Errorf("failed to connect to gRPC service: %w", err)
	}
	grpcClient := pb.NewFoodAnalyzerClient(conn)
	
	// Initialize Redis queue manager
	redisAddr := os.Getenv("REDIS_ADDR")
	if redisAddr == "" {
		redisAddr = "localhost:6379"
	}
	
	queueManager, err := NewQueueManager(redisAddr, logger)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize queue manager: %w", err)
	}


	// Initialize Fiber app
	app := fiber.New(fiber.Config{
		BodyLimit:                4 * 1024 * 1024 * 1024, // 4GB
		ServerHeader:             "FoodAnalyzer",
		DisableStartupMessage:    true,
		EnableTrustedProxyCheck:  true,
		ProxyHeader:              fiber.HeaderXForwardedFor,
		ErrorHandler:             customErrorHandler,
		DisableDefaultDate:       true,
		DisableDefaultContentType: true,
	})

	// Middleware
	app.Use(recover.New())
	app.Use(requestid.New())
	app.Use(fiberlogger.New(fiberlogger.Config{
		Format: "${time} ${status} ${method} ${path} ${latency} ${error}\n",
		Output: os.Stdout,
	}))
	app.Use(cors.New(cors.Config{
		AllowOrigins: "*",
		AllowHeaders: "Origin, Content-Type, Accept, Authorization",
		AllowMethods: "GET, POST, PUT, DELETE, OPTIONS",
	}))
	app.Use(compress.New(compress.Config{
		Level: compress.LevelBestSpeed,
	}))

	// Prometheus middleware
	app.Use(prometheusMiddleware())

	server := &Server{
		app:          app,
		grpcClient:   grpcClient,
		queueManager: queueManager,
		tracer:       tracer,
		logger:       logger,
	}

	// Routes
	server.setupRoutes()

	return server, nil
}

func (s *Server) setupRoutes() {
	// Health check
	s.app.Get("/health", s.healthCheck)

	// Metrics endpoint
	s.app.Get("/metrics", adaptor.HTTPHandler(promhttp.Handler()))

	// Main API endpoints
	api := s.app.Group("/api/v1")
	
	// Synchronous endpoint (backward compatibility)
	api.Post("/analyze", s.analyzeImage)
	
	// Async endpoints
	api.Post("/analyze/async", s.analyzeImageAsync)
	api.Get("/status/:jobId", s.getJobStatus)
	api.Get("/queue/stats", s.getQueueStats)
	
	// WebSocket endpoints
	api.Get("/ws/:jobId", websocket.New(s.jobStatusWebSocket))
	api.Get("/ws/analyze", websocket.New(s.analyzeWebSocket)) // Legacy (for real-time analysis)

	// Static files (if needed for web UI)
	s.app.Static("/", "./static")
}

func (s *Server) healthCheck(c *fiber.Ctx) error {
	ctx, span := s.tracer.Start(c.Context(), "health-check")
	defer span.End()

	// Check gRPC service
	grpcResp, err := s.grpcClient.HealthCheck(ctx, &pb.HealthCheckRequest{})
	if err != nil {
		span.RecordError(err)
		return c.Status(503).JSON(fiber.Map{
			"status": "unhealthy",
			"error":  err.Error(),
		})
	}

	// Build response
	components := make(map[string]interface{})
	for name, health := range grpcResp.Components {
		components[name] = fiber.Map{
			"healthy": health.Healthy,
			"status":  health.Status,
			"latency": health.LatencyMs,
		}
	}


	return c.JSON(fiber.Map{
		"status":     map[bool]string{true: "healthy", false: "unhealthy"}[grpcResp.Healthy],
		"components": components,
		"timestamp":  time.Now().Unix(),
	})
}

func (s *Server) analyzeImage(c *fiber.Ctx) error {
	ctx, span := s.tracer.Start(c.Context(), "analyze-image")
	defer span.End()

	requestID := c.Locals("requestid").(string)
	span.SetAttributes(attribute.String("request.id", requestID))

	// Parse multipart form
	form, err := c.MultipartForm()
	if err != nil {
		span.RecordError(err)
		return c.Status(400).JSON(fiber.Map{
			"error": "Invalid form data",
		})
	}

	// Get image file
	files := form.File["image"]
	if len(files) == 0 {
		return c.Status(400).JSON(fiber.Map{
			"error": "No image file provided",
		})
	}

	file := files[0]
	if file.Size > 50*1024*1024 { // 50MB limit
		return c.Status(400).JSON(fiber.Map{
			"error": "Image file too large (max 50MB)",
		})
	}

	// Read image data
	imageFile, err := file.Open()
	if err != nil {
		span.RecordError(err)
		return c.Status(400).JSON(fiber.Map{
			"error": "Failed to read image file",
		})
	}
	defer imageFile.Close()

	imageData, err := io.ReadAll(imageFile)
	if err != nil {
		span.RecordError(err)
		return c.Status(500).JSON(fiber.Map{
			"error": "Failed to read image data",
		})
	}

	// Parse options
	var req AnalyzeRequest
	if err := c.BodyParser(&req); err != nil {
		// Use defaults
		req.DetailedBreakdown = true
		req.ConfidenceThreshold = 0.3
	}

	// Create gRPC request
	grpcReq := &pb.AnalyzeImageRequest{
		ImageData:   imageData,
		ImageFormat: "jpeg", // TODO: Detect format
		RequestId:   requestID,
		Options: &pb.AnalysisOptions{
			DetailedBreakdown:    req.DetailedBreakdown,
			CustomFoods:         req.CustomFoods,
			ConfidenceThreshold: req.ConfidenceThreshold,
		},
	}

	// Call gRPC service
	start := time.Now()
	grpcResp, err := s.grpcClient.AnalyzeImage(ctx, grpcReq)
	duration := time.Since(start)
	
	if err != nil {
		span.RecordError(err)
		grpcErrors.Inc()
		s.logger.WithError(err).Error("gRPC call failed")
		return c.Status(500).JSON(fiber.Map{
			"error": "Analysis failed",
			"details": err.Error(),
		})
	}

	// Log performance metrics
	s.logger.WithFields(logrus.Fields{
		"request_id": requestID,
		"duration_ms": duration.Milliseconds(),
		"objects_detected": grpcResp.Metrics.ObjectsDetected,
		"cache_hit": grpcResp.Metrics.CacheHit,
	}).Info("Analysis completed")

	// Convert response
	response := s.convertGrpcResponse(grpcResp)

	return c.JSON(response)
}

func (s *Server) analyzeWebSocket(c *websocket.Conn) {
	defer c.Close()
	activeConnections.Inc()
	defer activeConnections.Dec()

	requestID := uuid.New().String()
	s.logger.WithField("request_id", requestID).Info("WebSocket connection established")

	for {
		var msg struct {
			Type      string `json:"type"`
			ImageData string `json:"image_data"`
			Options   AnalyzeRequest `json:"options"`
		}

		if err := c.ReadJSON(&msg); err != nil {
			if websocket.IsUnexpectedCloseError(err, websocket.CloseGoingAway, websocket.CloseAbnormalClosure) {
				s.logger.WithError(err).Error("WebSocket error")
			}
			break
		}

		if msg.Type == "analyze" {
			// Decode base64 image
			imageData, err := base64.StdEncoding.DecodeString(msg.ImageData)
			if err != nil {
				c.WriteJSON(fiber.Map{
					"type": "error",
					"error": "Invalid image data",
				})
				continue
			}

			// Create gRPC request
			grpcReq := &pb.AnalyzeImageRequest{
				ImageData:   imageData,
				ImageFormat: "jpeg",
				RequestId:   requestID,
				Options: &pb.AnalysisOptions{
					DetailedBreakdown:   msg.Options.DetailedBreakdown,
					CustomFoods:        msg.Options.CustomFoods,
					ConfidenceThreshold: msg.Options.ConfidenceThreshold,
				},
			}

			// Stream progress updates
			ctx := context.Background()
			stream, err := s.grpcClient.AnalyzeImageStream(ctx, grpcReq)
			if err != nil {
				c.WriteJSON(fiber.Map{
					"type": "error",
					"error": err.Error(),
				})
				continue
			}

			// Forward progress updates
			go func() {
				for {
					progress, err := stream.Recv()
					if err == io.EOF {
						break
					}
					if err != nil {
						s.logger.WithError(err).Error("Stream error")
						break
					}

					c.WriteJSON(fiber.Map{
						"type": "progress",
						"data": fiber.Map{
							"step":       progress.Step,
							"progress":   progress.Progress,
							"message":    progress.Message,
							"elapsed_ms": progress.ElapsedMs,
						},
					})
				}
			}()

			// Get final result
			grpcResp, err := s.grpcClient.AnalyzeImage(ctx, grpcReq)
			if err != nil {
				c.WriteJSON(fiber.Map{
					"type": "error",
					"error": err.Error(),
				})
				continue
			}

			// Send result
			c.WriteJSON(fiber.Map{
				"type": "result",
				"data": s.convertGrpcResponse(grpcResp),
			})
		}
	}
}

func (s *Server) convertGrpcResponse(grpcResp *pb.AnalyzeImageResponse) AnalyzeResponse {
	resp := AnalyzeResponse{
		RequestID: grpcResp.RequestId,
		Error:     grpcResp.Error,
	}

	if grpcResp.Result != nil {
		// Convert foods
		for _, food := range grpcResp.Result.Foods {
			f := FoodItem{
				Name:        food.Name,
				Confidence:  food.Confidence,
				Description: food.Description,
			}

			// Convert ingredients
			for _, ing := range food.Ingredients {
				ingredient := Ingredient{
					Name:       ing.Name,
					Type:       ing.Type,
					WeightG:    ing.WeightG,
					Confidence: ing.Confidence,
					Method:     ing.EstimationMethod,
				}

				f.Ingredients = append(f.Ingredients, ingredient)
			}

			resp.Foods = append(resp.Foods, f)
		}

		// Convert weight summary
		if grpcResp.Result.TotalNutrition != nil {
			resp.Weight = WeightSummary{
				TotalWeightG:  grpcResp.Result.TotalNutrition.TotalWeightG,
			}
		}

		// Include annotated image if available
		if len(grpcResp.Result.AnnotatedImage) > 0 {
			resp.Image = base64.StdEncoding.EncodeToString(grpcResp.Result.AnnotatedImage)
		}
	}

	// Include metrics
	if grpcResp.Metrics != nil {
		resp.Metrics = grpcResp.Metrics.StepTimesMs
	}

	return resp
}

func customErrorHandler(c *fiber.Ctx, err error) error {
	code := fiber.StatusInternalServerError
	if e, ok := err.(*fiber.Error); ok {
		code = e.Code
	}

	return c.Status(code).JSON(fiber.Map{
		"error": err.Error(),
		"code":  code,
	})
}

func prometheusMiddleware() fiber.Handler {
	return func(c *fiber.Ctx) error {
		start := time.Now()
		
		err := c.Next()
		
		duration := time.Since(start).Seconds()
		status := fmt.Sprintf("%d", c.Response().StatusCode())
		
		httpRequestDuration.WithLabelValues(c.Method(), c.Path(), status).Observe(duration)
		httpRequestsTotal.WithLabelValues(c.Method(), c.Path(), status).Inc()
		
		return err
	}
}


func (s *Server) Start(addr string) error {
	s.logger.WithField("address", addr).Info("Starting API server")
	return s.app.Listen(addr)
}

func (s *Server) Shutdown() error {
	s.logger.Info("Shutting down API server")
	return s.app.Shutdown()
}

func main() {
	// Create server
	server, err := NewServer()
	if err != nil {
		log.Fatalf("Failed to create server: %v", err)
	}

	// Handle shutdown gracefully
	go func() {
		sigChan := make(chan os.Signal, 1)
		signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)
		<-sigChan

		server.logger.Info("Received shutdown signal")
		if err := server.Shutdown(); err != nil {
			server.logger.WithError(err).Error("Failed to shutdown gracefully")
		}
	}()

	// Start server
	addr := os.Getenv("API_ADDR")
	if addr == "" {
		addr = ":8080"
	}

	if err := server.Start(addr); err != nil {
		log.Fatalf("Failed to start server: %v", err)
	}
}