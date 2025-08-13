#!/bin/bash
# Start ML Service

echo "Starting ML Service..."

# Check if venv exists
if [ ! -d "../../venv" ]; then
    echo "Virtual environment not found. Please create it first."
    exit 1
fi

# Activate virtual environment and start ML service
cd ../ml
source ../../venv/bin/activate
python ml_service.py