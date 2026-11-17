#!/bin/bash
#SBATCH --job-name=DS-BASE                     # Name of the job shown in SLURM queue
#SBATCH --ntasks=1                             # Number of tasks
#SBATCH --tasks-per-node=1                     # One task per node
#SBATCH --cpus-per-task=4                      # Number of CPUs allocated per task
#SBATCH --gpus=1                               # Request 1 GPU
#SBATCH --gpus-per-node=1                      # GPUs per node
#SBATCH --mem=32G                              # Request 32 GB of system memory
#SBATCH --constraint=a100,4gpus                # Request specific GPU Node (A100)
#SBATCH --time=01:00:00                        # Maximum runtime (HH:MM:SS)
#SBATCH --output=log/%x-%j.out                 # Redirect SLURM .out log to log/ directory

# ------------------------------
# Resolve directory paths
# ------------------------------
SCRIPT_DIR=$(pwd)

cd "$SCRIPT_DIR/../.."   # → Go to project root: Dist-DL-training/deepspeed
SIF="${SCRIPT_DIR}/../../environment.sif"

JOB_ID=${SLURM_JOB_ID:-manual}
EXPERIMENT_DIR="$SCRIPT_DIR"

# Log directories (all adjacent to SLURM script)
LOG_OUT_DIR="$EXPERIMENT_DIR/log"
# GPU_LOG_DIR="$EXPERIMENT_DIR/gpu_memory/$JOB_ID"
# CPU_LOG_DIR="$EXPERIMENT_DIR/cpu_memory/$JOB_ID"
mkdir -p "$LOG_OUT_DIR"

export HF_HOME=/ibex/user/$USER/.hf
export TRANSFORMERS_CACHE=/ibex/user/$USER/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/ibex/user/$USER/.cache/huggingface/datasets
export HF_MODULES_CACHE=/ibex/user/$USER/.cache/huggingface/modules
export XDG_CACHE_HOME=/ibex/user/$USER/.cache
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME"



EXPERIMENT_DIR="$SCRIPT_DIR"
MLFLOW_ROOT_DIR="$( cd "$SCRIPT_DIR/../../.." && pwd )"
MLFLOW_SERVER_DIR="$( cd "$MLFLOW_ROOT_DIR/mlflow/" && pwd )"


# === MLflow wiring ===
# === Where mlflow-server writes the URI ===
PUBLISH_DIR="$MLFLOW_SERVER_DIR/.mlflow"   # adjust if server uses a different path
URI_FILE="$PUBLISH_DIR/current_uri.txt"

# Wait until the server has written the file
for i in {1..60}; do
  if [[ -f "$URI_FILE" ]]; then
    break
  fi
  echo "Waiting for MLflow URI in $URI_FILE ..."
  sleep 2
done

if [[ ! -f "$URI_FILE" ]]; then
  echo "ERROR: Could not find MLflow URI file ($URI_FILE)"
  exit 1
fi

MLFLOW_URI="$(cat "$URI_FILE")"

echo "Using MLflow Tracking URI: $MLFLOW_URI"

# Set defaults for experiment + run group if not passed
: "${MLFLOW_EXPERIMENT_NAME:=deepspeed}"
: "${MLFLOW_RUN_GROUP:=${SLURM_JOB_NAME}-${SLURM_JOB_ID}}"


# ------------------------------
# Environment Setup
# ------------------------------
# module load dl-workshops deepspeed
module load singularity
module load cuda

# ------------------------------
# Launch Training
# ------------------------------
singularity exec -i --nv --env "SCRIPT_DIR=$SCRIPT_DIR,EXPERIMENT_DIR=$EXPERIMENT_DIR,LOG_OUT_DIR=$LOG_OUT_DIR,HF_HOME=$HF_HOME,TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE,HF_DATASETS_CACHE=$HF_DATASETS_CACHE,HF_MODULES_CACHE=$HF_MODULES_CACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME" $SIF python scripts/train.py --mlflow_uri=$MLFLOW_URI &

TRAIN_PID=$!

# ------------------------------
# Wait & Cleanup
# ------------------------------
wait $TRAIN_PID

