#\!/bin/bash

# Final deployment script

RESOURCE_GROUP="ortho-foodie-rg"
CONTAINER_NAME="ortho-foodie-app"
ACR_NAME="orthofoodieacr"
IMAGE_NAME="ortho-foodie:latest"

echo "========================================="
echo "Ortho Foodie Azure Container Deployment"
echo "========================================="

# Get ACR credentials
echo "Getting ACR credentials..."
ACR_LOGIN_SERVER=$(az acr show --name $ACR_NAME --query loginServer -o tsv)
ACR_USERNAME=$(az acr credential show --name $ACR_NAME --query username -o tsv)
ACR_PASSWORD=$(az acr credential show --name $ACR_NAME --query "passwords[0].value" -o tsv)

# Check if image exists
echo "Checking if image exists in ACR..."
IMAGE_EXISTS=$(az acr repository show --name $ACR_NAME --image $IMAGE_NAME 2>/dev/null)
if [ -z "$IMAGE_EXISTS" ]; then
    echo "ERROR: Image $IMAGE_NAME not found in ACR"
    echo "Please wait for the push to complete"
    exit 1
fi

echo "✓ Image found in ACR"

# Get OpenAI API key
if [ -z "$OPENAI_API_KEY" ]; then
    echo "OPENAI_API_KEY not found in environment"
    read -p "Enter your OpenAI API key: " OPENAI_API_KEY
fi

# Delete existing container if exists
echo "Checking for existing container..."
if az container show --resource-group $RESOURCE_GROUP --name $CONTAINER_NAME &>/dev/null; then
    echo "Deleting existing container..."
    az container delete \
        --resource-group $RESOURCE_GROUP \
        --name $CONTAINER_NAME \
        --yes
    echo "✓ Existing container deleted"
fi

# Create container instance
echo "Creating Azure Container Instance..."
DNS_LABEL="ortho-foodie-$(date +%s)"
az container create \
    --resource-group $RESOURCE_GROUP \
    --name $CONTAINER_NAME \
    --image $ACR_LOGIN_SERVER/$IMAGE_NAME \
    --registry-login-server $ACR_LOGIN_SERVER \
    --registry-username $ACR_USERNAME \
    --registry-password $ACR_PASSWORD \
    --dns-name-label $DNS_LABEL \
    --ports 8090 \
    --os-type Linux \
    --cpu 2 \
    --memory 8 \
    --environment-variables \
        OPENAI_API_KEY="$OPENAI_API_KEY" \
        BATCH_SIZE=1 \
        OMP_NUM_THREADS=2 \
        MKL_NUM_THREADS=2 \
        TORCH_NUM_THREADS=2 \
    --restart-policy OnFailure

echo "✓ Container instance created"

# Wait for container to be ready
echo "Waiting for container to start..."
sleep 30

# Get container details
CONTAINER_STATUS=$(az container show \
    --resource-group $RESOURCE_GROUP \
    --name $CONTAINER_NAME \
    --query instanceView.state -o tsv)

CONTAINER_FQDN=$(az container show \
    --resource-group $RESOURCE_GROUP \
    --name $CONTAINER_NAME \
    --query ipAddress.fqdn -o tsv)

CONTAINER_IP=$(az container show \
    --resource-group $RESOURCE_GROUP \
    --name $CONTAINER_NAME \
    --query ipAddress.ip -o tsv)

echo ""
echo "========================================="
echo "Deployment Complete\!"
echo "========================================="
echo "Container Status: $CONTAINER_STATUS"
echo "FQDN: $CONTAINER_FQDN"
echo "IP: $CONTAINER_IP"
echo "API URL: http://$CONTAINER_FQDN:8090"
echo ""
echo "Commands:"
echo "  View logs: az container logs --resource-group $RESOURCE_GROUP --name $CONTAINER_NAME"
echo "  Stream logs: az container attach --resource-group $RESOURCE_GROUP --name $CONTAINER_NAME"
echo "  Status: az container show --resource-group $RESOURCE_GROUP --name $CONTAINER_NAME --query instanceView.state"
echo ""

# Test the API
echo "Testing API..."
if curl -f -s "http://$CONTAINER_FQDN:8090/health" > /dev/null 2>&1; then
    echo "✓ API is responding"
else
    echo "⚠ API not responding yet. Check logs for details."
fi
