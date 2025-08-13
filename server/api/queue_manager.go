package main

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/google/uuid"
	"github.com/redis/go-redis/v9"
	"github.com/sirupsen/logrus"
)

const (
	// Queue names
	QueuePremium  = "food:queue:premium"
	QueueStandard = "food:queue:standard"
	QueueFree     = "food:queue:free"
	
	// Job status
	StatusQueued     = "queued"
	StatusProcessing = "processing"
	StatusCompleted  = "completed"
	StatusFailed     = "failed"
	
	// Redis keys
	JobPrefix    = "food:job:"
	ResultPrefix = "food:result:"
	
	// TTL
	ResultTTL = 1 * time.Hour
	JobTTL    = 24 * time.Hour
)

type Job struct {
	ID          string                 `json:"id"`
	UserID      string                 `json:"user_id"`
	ImageData   []byte                 `json:"image_data"`
	Options     map[string]interface{} `json:"options"`
	Priority    int                    `json:"priority"`
	Status      string                 `json:"status"`
	QueuedAt    time.Time             `json:"queued_at"`
	StartedAt   *time.Time            `json:"started_at,omitempty"`
	CompletedAt *time.Time            `json:"completed_at,omitempty"`
	Error       string                 `json:"error,omitempty"`
	Progress    int                    `json:"progress"`
	ResultID    string                 `json:"result_id,omitempty"`
}

type QueueManager struct {
	client *redis.Client
	logger *logrus.Logger
}

func NewQueueManager(redisAddr string, logger *logrus.Logger) (*QueueManager, error) {
	opts := &redis.Options{
		Addr:         redisAddr,
		Password:     "", // no password
		DB:           0,
		PoolSize:     10,
		MinIdleConns: 5,
		MaxRetries:   3,
	}
	
	client := redis.NewClient(opts)
	
	// Test connection
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	
	if err := client.Ping(ctx).Err(); err != nil {
		return nil, fmt.Errorf("failed to connect to Redis: %w", err)
	}
	
	return &QueueManager{
		client: client,
		logger: logger,
	}, nil
}

// SubmitJob adds a new job to the appropriate queue
func (qm *QueueManager) SubmitJob(ctx context.Context, userID string, imageData []byte, options map[string]interface{}, userTier string) (*Job, error) {
	job := &Job{
		ID:        uuid.New().String(),
		UserID:    userID,
		ImageData: imageData,
		Options:   options,
		Status:    StatusQueued,
		QueuedAt:  time.Now(),
		Progress:  0,
	}
	
	// Determine queue and priority based on user tier
	var queueName string
	switch userTier {
	case "premium":
		queueName = QueuePremium
		job.Priority = 0
	case "standard":
		queueName = QueueStandard
		job.Priority = 5
	default:
		queueName = QueueFree
		job.Priority = 10
	}
	
	// Store job data
	jobKey := JobPrefix + job.ID
	jobData, err := json.Marshal(job)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal job: %w", err)
	}
	
	pipe := qm.client.Pipeline()
	pipe.Set(ctx, jobKey, jobData, JobTTL)
	
	// Add to queue with score (priority + timestamp for FIFO within priority)
	score := float64(job.Priority)*1e10 + float64(job.QueuedAt.Unix())
	pipe.ZAdd(ctx, queueName, redis.Z{
		Score:  score,
		Member: job.ID,
	})
	
	if _, err := pipe.Exec(ctx); err != nil {
		return nil, fmt.Errorf("failed to submit job: %w", err)
	}
	
	qm.logger.WithFields(logrus.Fields{
		"job_id": job.ID,
		"queue":  queueName,
		"priority": job.Priority,
	}).Info("Job submitted to queue")
	
	return job, nil
}

// GetJob retrieves job information
func (qm *QueueManager) GetJob(ctx context.Context, jobID string) (*Job, error) {
	jobKey := JobPrefix + jobID
	data, err := qm.client.Get(ctx, jobKey).Result()
	if err == redis.Nil {
		return nil, fmt.Errorf("job not found: %s", jobID)
	} else if err != nil {
		return nil, fmt.Errorf("failed to get job: %w", err)
	}
	
	var job Job
	if err := json.Unmarshal([]byte(data), &job); err != nil {
		return nil, fmt.Errorf("failed to unmarshal job: %w", err)
	}
	
	return &job, nil
}

// UpdateJobStatus updates the status and progress of a job
func (qm *QueueManager) UpdateJobStatus(ctx context.Context, jobID string, status string, progress int, errorMsg string) error {
	job, err := qm.GetJob(ctx, jobID)
	if err != nil {
		return err
	}
	
	job.Status = status
	job.Progress = progress
	
	now := time.Now()
	switch status {
	case StatusProcessing:
		job.StartedAt = &now
	case StatusCompleted, StatusFailed:
		job.CompletedAt = &now
		if errorMsg != "" {
			job.Error = errorMsg
		}
	}
	
	jobKey := JobPrefix + jobID
	jobData, err := json.Marshal(job)
	if err != nil {
		return fmt.Errorf("failed to marshal job: %w", err)
	}
	
	if err := qm.client.Set(ctx, jobKey, jobData, JobTTL).Err(); err != nil {
		return fmt.Errorf("failed to update job: %w", err)
	}
	
	// Publish status update for WebSocket subscribers
	updateMsg, _ := json.Marshal(map[string]interface{}{
		"job_id":   jobID,
		"status":   status,
		"progress": progress,
		"error":    errorMsg,
	})
	qm.client.Publish(ctx, "job:status:"+jobID, updateMsg)
	
	return nil
}

// GetNextJob retrieves the next job from the highest priority queue
func (qm *QueueManager) GetNextJob(ctx context.Context) (*Job, error) {
	queues := []string{QueuePremium, QueueStandard, QueueFree}
	
	for _, queue := range queues {
		// Get job with lowest score (highest priority, oldest)
		result, err := qm.client.ZPopMin(ctx, queue, 1).Result()
		if err != nil || len(result) == 0 {
			continue
		}
		
		jobID := result[0].Member.(string)
		job, err := qm.GetJob(ctx, jobID)
		if err != nil {
			qm.logger.WithError(err).WithField("job_id", jobID).Error("Failed to get job data")
			continue
		}
		
		// Mark as processing
		if err := qm.UpdateJobStatus(ctx, jobID, StatusProcessing, 10, ""); err != nil {
			qm.logger.WithError(err).WithField("job_id", jobID).Error("Failed to update job status")
		}
		
		return job, nil
	}
	
	return nil, fmt.Errorf("no jobs available")
}

// GetBatch retrieves multiple jobs for batch processing
func (qm *QueueManager) GetBatch(ctx context.Context, batchSize int) ([]*Job, error) {
	var jobs []*Job
	
	for i := 0; i < batchSize; i++ {
		job, err := qm.GetNextJob(ctx)
		if err != nil {
			break // No more jobs available
		}
		jobs = append(jobs, job)
	}
	
	if len(jobs) == 0 {
		return nil, fmt.Errorf("no jobs available")
	}
	
	qm.logger.WithField("batch_size", len(jobs)).Info("Retrieved batch of jobs")
	return jobs, nil
}

// StoreResult stores the processing result
func (qm *QueueManager) StoreResult(ctx context.Context, jobID string, result interface{}) error {
	resultKey := ResultPrefix + jobID
	resultData, err := json.Marshal(result)
	if err != nil {
		return fmt.Errorf("failed to marshal result: %w", err)
	}
	
	if err := qm.client.Set(ctx, resultKey, resultData, ResultTTL).Err(); err != nil {
		return fmt.Errorf("failed to store result: %w", err)
	}
	
	// Update job with result ID
	if err := qm.UpdateJobStatus(ctx, jobID, StatusCompleted, 100, ""); err != nil {
		return err
	}
	
	job, _ := qm.GetJob(ctx, jobID)
	if job != nil {
		job.ResultID = jobID
		jobKey := JobPrefix + jobID
		jobData, _ := json.Marshal(job)
		qm.client.Set(ctx, jobKey, jobData, JobTTL)
	}
	
	return nil
}

// GetResult retrieves the processing result
func (qm *QueueManager) GetResult(ctx context.Context, jobID string) (map[string]interface{}, error) {
	resultKey := ResultPrefix + jobID
	data, err := qm.client.Get(ctx, resultKey).Result()
	if err == redis.Nil {
		return nil, fmt.Errorf("result not found for job: %s", jobID)
	} else if err != nil {
		return nil, fmt.Errorf("failed to get result: %w", err)
	}
	
	var result map[string]interface{}
	if err := json.Unmarshal([]byte(data), &result); err != nil {
		return nil, fmt.Errorf("failed to unmarshal result: %w", err)
	}
	
	return result, nil
}

// GetQueueDepth returns the number of jobs in each queue
func (qm *QueueManager) GetQueueDepth(ctx context.Context) (map[string]int64, error) {
	depths := make(map[string]int64)
	
	queues := []string{QueuePremium, QueueStandard, QueueFree}
	for _, queue := range queues {
		count, err := qm.client.ZCard(ctx, queue).Result()
		if err != nil {
			return nil, fmt.Errorf("failed to get queue depth for %s: %w", queue, err)
		}
		depths[queue] = count
	}
	
	return depths, nil
}

// SubscribeToJobStatus subscribes to job status updates
func (qm *QueueManager) SubscribeToJobStatus(ctx context.Context, jobID string) <-chan string {
	pubsub := qm.client.Subscribe(ctx, "job:status:"+jobID)
	ch := make(chan string)
	
	go func() {
		defer close(ch)
		defer pubsub.Close()
		
		for {
			select {
			case <-ctx.Done():
				return
			case msg := <-pubsub.Channel():
				ch <- msg.Payload
			}
		}
	}()
	
	return ch
}

// Close closes the Redis connection
func (qm *QueueManager) Close() error {
	return qm.client.Close()
}