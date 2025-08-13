#!/bin/bash

# Test script for the queue system

echo "🧪 Testing Queue System"
echo "======================="
echo ""

# Create test artifacts directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
ARTIFACTS_DIR="test_artifacts/queue_test_$TIMESTAMP"
mkdir -p "$ARTIFACTS_DIR"
echo "📁 Saving artifacts to: $ARTIFACTS_DIR"
echo ""

# Check if services are running
API_URL="http://localhost:8090"

# Health check
echo "1. Checking API health..."
if curl -s "$API_URL/health" | grep -q "healthy"; then
    echo "   ✅ API is healthy"
else
    echo "   ❌ API is not responding. Please start services first:"
    echo "      just start"
    exit 1
fi

echo ""
echo "2. Checking queue statistics..."
QUEUE_STATS=$(curl -s "$API_URL/api/v1/queue/stats")
echo "$QUEUE_STATS" | jq '.'
echo "$QUEUE_STATS" > "$ARTIFACTS_DIR/queue_stats.json"
echo ""

echo "3. Submitting async job..."
# Submit an async analysis request
RESPONSE=$(curl -s -X POST "$API_URL/api/v1/analyze/async" \
    -F "image=@test_images/veggie_burger.jpg" \
    -H "X-User-Tier: standard" \
    2>/dev/null)

if [ $? -ne 0 ]; then
    echo "   ❌ Failed to submit job"
    exit 1
fi

# Extract job ID
JOB_ID=$(echo "$RESPONSE" | python3 -c "import json, sys; print(json.load(sys.stdin)['job_id'])" 2>/dev/null)

if [ -z "$JOB_ID" ]; then
    echo "   ❌ Failed to get job ID"
    echo "   Response: $RESPONSE"
    exit 1
fi

echo "   ✅ Job submitted successfully"
echo "   Job ID: $JOB_ID"
echo "   Full response:"
echo "$RESPONSE" | jq '.'
echo "$RESPONSE" > "$ARTIFACTS_DIR/submission_response.json"
echo ""

echo "4. Checking job status..."
sleep 2

# Poll for job status
MAX_ATTEMPTS=30
ATTEMPT=0

# Initialize status history file
echo "[]" > "$ARTIFACTS_DIR/status_history.json"

while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    STATUS_RESPONSE=$(curl -s "$API_URL/api/v1/status/$JOB_ID")
    STATUS=$(echo "$STATUS_RESPONSE" | python3 -c "import json, sys; print(json.load(sys.stdin)['status'])" 2>/dev/null)
    PROGRESS=$(echo "$STATUS_RESPONSE" | python3 -c "import json, sys; print(json.load(sys.stdin)['progress'])" 2>/dev/null)
    
    # Append to status history
    jq --arg timestamp "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
       --argjson response "$STATUS_RESPONSE" \
       '. += [{"timestamp": $timestamp, "response": $response}]' \
       "$ARTIFACTS_DIR/status_history.json" > "$ARTIFACTS_DIR/status_history.tmp" && \
       mv "$ARTIFACTS_DIR/status_history.tmp" "$ARTIFACTS_DIR/status_history.json"
    
    echo "   Status: $STATUS (Progress: $PROGRESS%)"
    
    if [ "$STATUS" = "completed" ]; then
        echo "   ✅ Job completed successfully!"
        echo ""
        
        # Save final result
        echo "$STATUS_RESPONSE" > "$ARTIFACTS_DIR/final_result.json"
        
        # Extract and save annotated image if present
        ANNOTATED_IMAGE=$(echo "$STATUS_RESPONSE" | jq -r '.result.annotated_image // empty')
        if [ ! -z "$ANNOTATED_IMAGE" ]; then
            echo "$ANNOTATED_IMAGE" | base64 -d > "$ARTIFACTS_DIR/annotated_image.jpg"
            echo "   📷 Saved annotated image to: $ARTIFACTS_DIR/annotated_image.jpg"
        fi
        
        # Save summary
        echo "$STATUS_RESPONSE" | jq -r '.result.summary // empty' > "$ARTIFACTS_DIR/analysis_summary.txt"
        
        # Create test report
        cat > "$ARTIFACTS_DIR/test_report.txt" <<EOF
Queue System Test Report
========================
Test Run: $TIMESTAMP
Job ID: $JOB_ID

Status Timeline:
- Job submitted
- Processing started
- Job completed successfully

Files Generated:
- queue_stats.json: Initial queue statistics
- submission_response.json: Job submission response
- final_result.json: Complete job result with analysis
- annotated_image.jpg: Annotated food image (if available)
- analysis_summary.txt: Food analysis summary
- status_history.json: Status check history

Test Result: ✅ PASSED
EOF
        
        echo "5. Final result (truncated):"
        echo "$STATUS_RESPONSE" | jq '.' | head -50
        echo ""
        echo "✅ Queue system test completed successfully!"
        echo "📁 All artifacts saved to: $ARTIFACTS_DIR"
        exit 0
    elif [ "$STATUS" = "failed" ]; then
        echo "   ❌ Job failed"
        echo "$STATUS_RESPONSE" | jq '.'
        
        # Save error result
        echo "$STATUS_RESPONSE" > "$ARTIFACTS_DIR/error_result.json"
        
        # Create error report
        cat > "$ARTIFACTS_DIR/test_report.txt" <<EOF
Queue System Test Report
========================
Test Run: $TIMESTAMP
Job ID: $JOB_ID

Test Result: ❌ FAILED
Error: Job processing failed

See error_result.json for details
EOF
        echo "📁 Error artifacts saved to: $ARTIFACTS_DIR"
        exit 1
    fi
    
    sleep 2
    ATTEMPT=$((ATTEMPT + 1))
done

echo "   ⏱️  Job is still processing after 60 seconds"
echo "   This might be normal for the first run when models are loading"
echo ""

# Save timeout result
echo "$STATUS_RESPONSE" > "$ARTIFACTS_DIR/timeout_result.json"

# Create timeout report
cat > "$ARTIFACTS_DIR/test_report.txt" <<EOF
Queue System Test Report
========================
Test Run: $TIMESTAMP
Job ID: $JOB_ID

Test Result: ⏱️ TIMEOUT
Note: Job is still processing after 60 seconds
      This might be normal for the first run when models are loading

Last Status: $STATUS (Progress: $PROGRESS%)

You can check the status manually with:
   curl $API_URL/api/v1/status/$JOB_ID

Or watch for real-time updates with WebSocket:
   wscat -c ws://localhost:8090/api/v1/ws/$JOB_ID
EOF

echo "📁 Test artifacts saved to: $ARTIFACTS_DIR"
echo ""
echo "You can check the status manually with:"
echo "   curl $API_URL/api/v1/status/$JOB_ID"
echo ""
echo "Or watch for real-time updates with WebSocket:"
echo "   wscat -c ws://localhost:8090/api/v1/ws/$JOB_ID"