#!/bin/bash
# Start API Server

echo "Starting API Server..."

# Set API address to avoid port conflicts
export API_ADDR=:8090

cd ../api
go run api_server.go