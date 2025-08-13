package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"time"

	"github.com/gofiber/fiber/v2"
	"github.com/gofiber/websocket/v2"
	"go.opentelemetry.io/otel/attribute"
)

// AsyncAnalyzeRequest represents the async analysis request
type AsyncAnalyzeRequest struct {
	DetailedBreakdown   bool     `json:"detailed_breakdown"`
	CustomFoods         []string `json:"custom_foods"`
	ConfidenceThreshold float32  `json:"confidence_threshold"`
	UserTier            string   `json:"user_tier"` // premium, standard, free
}

// AsyncAnalyzeResponse represents the async analysis response
type AsyncAnalyzeResponse struct {
	JobID      string    `json:"job_id"`
	Status     string    `json:"status"`
	StatusURL  string    `json:"status_url"`
	WebSocketURL string  `json:"websocket_url"`
	QueuePosition int    `json:"queue_position,omitempty"`
	EstimatedTime int    `json:"estimated_time_seconds,omitempty"`
	QueuedAt   time.Time `json:"queued_at"`
}

// JobStatusResponse represents the job status response
type JobStatusResponse struct {
	JobID       string                 `json:"job_id"`
	Status      string                 `json:"status"`
	Progress    int                    `json:"progress"`
	Error       string                 `json:"error,omitempty"`
	Result      map[string]interface{} `json:"result,omitempty"`
	QueuedAt    time.Time             `json:"queued_at"`
	StartedAt   *time.Time            `json:"started_at,omitempty"`
	CompletedAt *time.Time            `json:"completed_at,omitempty"`
}

// analyzeImageAsync handles async image analysis requests
func (s *Server) analyzeImageAsync(c *fiber.Ctx) error {
	ctx, span := s.tracer.Start(c.Context(), "analyze-image-async")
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

	// Parse request options
	var req AsyncAnalyzeRequest
	if err := c.BodyParser(&req); err != nil {
		// Use defaults if parsing fails
		req.UserTier = "free"
	}

	// Get user tier from header or use default
	userTier := c.Get("X-User-Tier", req.UserTier)
	if userTier == "" {
		userTier = "free"
	}

	// Get user ID from header or generate one
	userID := c.Get("X-User-ID", "anonymous")

	// Prepare options
	options := map[string]interface{}{
		"detailed_breakdown":   req.DetailedBreakdown,
		"custom_foods":        req.CustomFoods,
		"confidence_threshold": req.ConfidenceThreshold,
		"request_id":          requestID,
	}

	// Submit job to queue
	job, err := s.queueManager.SubmitJob(ctx, userID, imageData, options, userTier)
	if err != nil {
		span.RecordError(err)
		s.logger.WithError(err).Error("Failed to submit job to queue")
		return c.Status(500).JSON(fiber.Map{
			"error": "Failed to queue job",
		})
	}

	// Get queue depth for position estimate
	depths, _ := s.queueManager.GetQueueDepth(ctx)
	var queuePosition int
	switch userTier {
	case "premium":
		queuePosition = int(depths[QueuePremium])
	case "standard":
		queuePosition = int(depths[QueueStandard])
	default:
		queuePosition = int(depths[QueueFree])
	}

	// Estimate processing time (20s per batch of 8, plus queue position)
	estimatedTime := (queuePosition/8)*20 + 20

	// Return immediate response with job ID
	response := AsyncAnalyzeResponse{
		JobID:         job.ID,
		Status:        job.Status,
		StatusURL:     fmt.Sprintf("/api/v1/status/%s", job.ID),
		WebSocketURL:  fmt.Sprintf("ws://%s/api/v1/ws/%s", c.Hostname(), job.ID),
		QueuePosition: queuePosition,
		EstimatedTime: estimatedTime,
		QueuedAt:      job.QueuedAt,
	}

	span.SetAttributes(
		attribute.String("job.id", job.ID),
		attribute.String("user.tier", userTier),
		attribute.Int("queue.position", queuePosition),
	)

	s.logger.WithFields(map[string]interface{}{
		"job_id":        job.ID,
		"user_tier":     userTier,
		"queue_position": queuePosition,
	}).Info("Job queued successfully")

	return c.Status(202).JSON(response) // 202 Accepted
}

// getJobStatus retrieves the status of a job
func (s *Server) getJobStatus(c *fiber.Ctx) error {
	ctx, span := s.tracer.Start(c.Context(), "get-job-status")
	defer span.End()

	jobID := c.Params("jobId")
	if jobID == "" {
		return c.Status(400).JSON(fiber.Map{
			"error": "Job ID is required",
		})
	}

	span.SetAttributes(attribute.String("job.id", jobID))

	// Get job from queue manager
	job, err := s.queueManager.GetJob(ctx, jobID)
	if err != nil {
		span.RecordError(err)
		s.logger.WithError(err).WithField("job_id", jobID).Error("Failed to get job")
		return c.Status(404).JSON(fiber.Map{
			"error": fmt.Sprintf("Job not found: %v", err),
		})
	}

	response := JobStatusResponse{
		JobID:       job.ID,
		Status:      job.Status,
		Progress:    job.Progress,
		Error:       job.Error,
		QueuedAt:    job.QueuedAt,
		StartedAt:   job.StartedAt,
		CompletedAt: job.CompletedAt,
	}

	// If job is completed, get the result
	if job.Status == StatusCompleted {
		result, err := s.queueManager.GetResult(ctx, jobID)
		if err != nil {
			s.logger.WithError(err).WithField("job_id", jobID).Warn("Failed to get job result")
		} else {
			response.Result = result
		}
	}

	// Support long-polling if requested
	if c.Query("wait") == "true" && job.Status != StatusCompleted && job.Status != StatusFailed {
		timeout := 30 * time.Second
		if t := c.Query("timeout"); t != "" {
			if duration, err := time.ParseDuration(t); err == nil && duration > 0 && duration <= 60*time.Second {
				timeout = duration
			}
		}

		// Subscribe to job updates
		updateChan := s.queueManager.SubscribeToJobStatus(ctx, jobID)
		
		select {
		case <-time.After(timeout):
			// Timeout, return current status
		case update := <-updateChan:
			// Got an update, parse and update response
			var updateData map[string]interface{}
			if err := json.Unmarshal([]byte(update), &updateData); err == nil {
				if status, ok := updateData["status"].(string); ok {
					response.Status = status
				}
				if progress, ok := updateData["progress"].(float64); ok {
					response.Progress = int(progress)
				}
				if errorMsg, ok := updateData["error"].(string); ok && errorMsg != "" {
					response.Error = errorMsg
				}
			}
			
			// If completed, try to get result
			if response.Status == StatusCompleted {
				if result, err := s.queueManager.GetResult(ctx, jobID); err == nil {
					response.Result = result
				}
			}
		case <-ctx.Done():
			// Context cancelled
		}
	}

	return c.JSON(response)
}

// jobStatusWebSocket handles WebSocket connections for real-time job updates
func (s *Server) jobStatusWebSocket(c *websocket.Conn) {
	defer c.Close()
	
	// Get job ID from URL params
	jobID := c.Params("jobId")
	if jobID == "" {
		c.WriteMessage(websocket.TextMessage, []byte(`{"error":"Job ID is required"}`))
		return
	}

	ctx := context.Background()
	s.logger.WithField("job_id", jobID).Info("WebSocket connection established for job status")

	// Subscribe to job updates
	updateChan := s.queueManager.SubscribeToJobStatus(ctx, jobID)

	// Send initial status
	if job, err := s.queueManager.GetJob(ctx, jobID); err == nil {
		status := map[string]interface{}{
			"job_id":   job.ID,
			"status":   job.Status,
			"progress": job.Progress,
		}
		if data, err := json.Marshal(status); err == nil {
			c.WriteMessage(websocket.TextMessage, data)
		}
	}

	// Handle incoming messages and send updates
	go func() {
		for {
			// Read message (for ping/pong)
			if _, _, err := c.ReadMessage(); err != nil {
				s.logger.WithError(err).WithField("job_id", jobID).Debug("WebSocket read error")
				break
			}
		}
	}()

	// Send updates as they come
	for {
		select {
		case update, ok := <-updateChan:
			if !ok {
				return
			}
			
			// Send update to client
			if err := c.WriteMessage(websocket.TextMessage, []byte(update)); err != nil {
				s.logger.WithError(err).WithField("job_id", jobID).Debug("Failed to send WebSocket message")
				return
			}

			// Check if job is complete
			var updateData map[string]interface{}
			if err := json.Unmarshal([]byte(update), &updateData); err == nil {
				if status, ok := updateData["status"].(string); ok {
					if status == StatusCompleted || status == StatusFailed {
						// Send final result if completed
						if status == StatusCompleted {
							if result, err := s.queueManager.GetResult(ctx, jobID); err == nil {
								finalMsg := map[string]interface{}{
									"job_id": jobID,
									"status": status,
									"result": result,
								}
								if data, err := json.Marshal(finalMsg); err == nil {
									c.WriteMessage(websocket.TextMessage, data)
								}
							}
						}
						// Close connection after sending final status
						time.Sleep(1 * time.Second)
						return
					}
				}
			}

		case <-ctx.Done():
			return
		}
	}
}

// getQueueStats returns current queue statistics
func (s *Server) getQueueStats(c *fiber.Ctx) error {
	ctx, span := s.tracer.Start(c.Context(), "get-queue-stats")
	defer span.End()

	depths, err := s.queueManager.GetQueueDepth(ctx)
	if err != nil {
		span.RecordError(err)
		return c.Status(500).JSON(fiber.Map{
			"error": "Failed to get queue statistics",
		})
	}

	// Calculate estimated wait times
	stats := map[string]interface{}{
		"queues": map[string]interface{}{
			"premium": map[string]interface{}{
				"depth":          depths[QueuePremium],
				"estimated_wait": (depths[QueuePremium] / 8) * 20, // seconds
			},
			"standard": map[string]interface{}{
				"depth":          depths[QueueStandard],
				"estimated_wait": (depths[QueueStandard] / 8) * 20,
			},
			"free": map[string]interface{}{
				"depth":          depths[QueueFree],
				"estimated_wait": (depths[QueueFree] / 8) * 20,
			},
		},
		"total_jobs": depths[QueuePremium] + depths[QueueStandard] + depths[QueueFree],
		"timestamp":  time.Now().Unix(),
	}

	return c.JSON(stats)
}