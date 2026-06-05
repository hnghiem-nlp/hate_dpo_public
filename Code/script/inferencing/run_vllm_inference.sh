#!/bin/bash
#SBATCH --qos=<qos>
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32GB
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --time=6:00:00
#SBATCH --output="slurm_output/slurm-%A.out"

### SCRIPT TO PERFORM K-SHOT INFERENCE FOR VLLM MODELS ### 
### This script launches a vLLM server and then runs inference ###

source ~/.bashrc

# Check for required environment variables
if [ -z "$PYTHONPATH" ]; then
    echo "ERROR: PYTHONPATH environment variable is not set. Please set it before running this script."
    exit 1
fi

if [ -z "$HF_HOME" ]; then
    echo "ERROR: HF_HOME environment variable is not set. Please set it before running this script."
    exit 1
fi

# Go to project root
cd "$PYTHONPATH"

# Parse command-line arguments
# Usage: sbatch run_vllm_inference.job <domain> <order> <k_shot> <n_sample> <seed> <model_name> [port]
DOMAIN=${1:-"hatexplain"}
ORDER=${2:-"label"}
K_SHOT=${3:-16}
N_SAMPLE=${4:-0}
SEED=${5:-42}
PORT=${6:-8500}
MODEL_NAME=${7:-"$MODELS_DIR/Qwen/Qwen2.5-32B-Instruct-AWQ"}

# Validate required arguments
if [ -z "$DOMAIN" ]; then
    echo "ERROR: Domain argument is required. Usage: sbatch run_vllm_inference.job <domain> <order> <k_shot> <n_sample> <seed> <model_name> [port]"
    exit 1
fi

if [ -z "$MODEL_NAME" ]; then
    echo "ERROR: Model name/path is required. Usage: sbatch run_vllm_inference.job <domain> <order> <k_shot> <n_sample> <seed> <model_name> [port]"
    exit 1
fi

echo "=========================================="
echo "VLLM INFERENCE JOB"
echo "=========================================="
echo "Domain: $DOMAIN"
echo "Order: $ORDER"
echo "K-shot: $K_SHOT"
echo "N-sample: $N_SAMPLE"
echo "Seed: $SEED"
echo "Model: $MODEL_NAME"
echo "Port: $PORT"
echo "=========================================="

# Function to check if vLLM server is ready
check_vllm_ready() {
    local port=$1
    local max_attempts=60
    local attempt=0
    
    echo "Waiting for vLLM server to be ready on port $port..."
    while [ $attempt -lt $max_attempts ]; do
        # Check if server is responding by querying the models endpoint
        if curl -s "http://localhost:$port/v1/models" > /dev/null 2>&1; then
            echo "vLLM server is ready!"
            return 0
        fi
        attempt=$((attempt + 1))
        echo "Attempt $attempt/$max_attempts: Server not ready yet, waiting 5 seconds..."
        sleep 5
    done
    
    echo "ERROR: vLLM server did not become ready within $((max_attempts * 5)) seconds"
    return 1
}

# Function to cleanup vLLM server
cleanup_vllm() {
    if [ ! -z "$VLLM_PID" ]; then
        echo "Stopping vLLM server (PID: $VLLM_PID)..."
        kill $VLLM_PID 2>/dev/null
        wait $VLLM_PID 2>/dev/null
        echo "vLLM server stopped."
    fi
}

# Set trap to cleanup on exit
trap cleanup_vllm EXIT

# Step 1: Launch vLLM server
echo ""
echo "=========================================="
echo "STEP 1: Launching vLLM server"
echo "=========================================="

# Activate vllm environment
conda activate smarter

# Load required modules
module load gcc
module load cuda

# Verify CUDA is available
echo "Verifying CUDA availability..."
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA device count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)" || {
    echo "WARNING: CUDA check failed, but continuing..."
}

# Set VLLM attention backend
# unset VLLM_ATTENTION_BACKEND
export VLLM_ATTENTION_BACKEND=XFORMERS

# Determine if model is AWQ (for quantization flag)
QUANTIZATION_FLAG=""
if [[ "$MODEL_NAME" == *"AWQ"* ]] || [[ "$MODEL_NAME" == *"awq"* ]]; then
    QUANTIZATION_FLAG="--quantization awq_marlin"
    echo "Detected AWQ model, enabling AWQ quantization"
fi

# Launch vLLM server in background
echo "Starting vLLM server with model: $MODEL_NAME on port $PORT"
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --max-model-len 2304 \
  --gpu-memory-utilization 0.8 \
  --tensor-parallel-size 1 \
  --dtype auto \
  --enforce-eager \
  $QUANTIZATION_FLAG \
  > "${PYTHONPATH}/Code/script/slurm_output/vllm-server-${SLURM_JOB_ID}.log" 2>&1 &

VLLM_PID=$!
echo "vLLM server started with PID: $VLLM_PID"

# Deactivate vllm environment
conda deactivate

# Step 2: Wait for server to be ready
echo ""
echo "=========================================="
echo "STEP 2: Waiting for vLLM server to be ready"
echo "=========================================="

if ! check_vllm_ready "$PORT"; then
    echo "ERROR: Failed to start vLLM server"
    cleanup_vllm
    exit 1
fi

# Step 3: Run inference
echo ""
echo "=========================================="
echo "STEP 3: Running k-shot inference"
echo "=========================================="

# Activate llm environment
conda activate smarter

# Run k-shot inference command
python Code/inference/kshot_inference.py \
--domain "$DOMAIN" \
--data_dir "Data/testing" \
--def_path "Data/training" \
--def_file "definition_config.json" \
--order "$ORDER" \
--k_shot "$K_SHOT" \
--n_sample "$N_SAMPLE" \
--seed "$SEED" \
--batch_size 8 \
--model_name "$MODEL_NAME" \
--port "$PORT" \
--save_path "Result/kshot"

INFERENCE_EXIT_CODE=$?

conda deactivate

# Step 4: Cleanup
echo ""
echo "=========================================="
echo "STEP 4: Cleaning up"
echo "=========================================="
cleanup_vllm

# Exit with inference exit code
if [ $INFERENCE_EXIT_CODE -eq 0 ]; then
    echo "Inference completed successfully!"
else
    echo "Inference failed with exit code: $INFERENCE_EXIT_CODE"
fi

exit $INFERENCE_EXIT_CODE

