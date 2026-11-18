#!/bin/bash
#SBATCH --job-name=F-B-1G1N     	          	    # Job name
#SBATCH --output=logs/%x-%j.out             	    # Standard output
#SBATCH --ntasks=1   		                          # Total MPI tasks
#SBATCH --tasks-per-node=1      	                # MPI tasks per node
#SBATCH --gpus=1                            	    # Total GPUs per node
#SBATCH --gpus-per-node=1                   	    # GPUs allocated per node
#SBATCH --constraint=a100,4gpus                   # Request specific GPU Node (A100)
#SBATCH --cpus-per-task=4		                      # CPU cores per task
#SBATCH --time=00:30:00                        	  # HH:MM:SS
#SBATCH --mem=64G		                              # Total memory per node

source env_vars.sh

# Load and activate conda environment
module load cuda
module load singularity

# Setup Wandb online logging
# export WANDB_MODE=online
# export EXPERIMENT="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"
# export WANDB_DIR=${LOG_DIR}/$EXPERIMENT/wandb_runs
# mkdir -p $WANDB_DIR
# export WANDB_RUN_ID="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"
# export WANDB_NAME="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"

# Export caching to user space
export HF_HOME=/ibex/user/$USER/.hf
export TRANSFORMERS_CACHE=/ibex/user/$USER/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/ibex/user/$USER/.cache/huggingface/datasets
export HF_MODULES_CACHE=/ibex/user/$USER/.cache/huggingface/modules
export XDG_CACHE_HOME=/ibex/user/$USER/.cache
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME"

# Wandb API key for later sync (online mode)
# export WANDB_API_KEY=${WANDB_API_KEY}

EXPERIMENT_DIR="$(pwd)"
SIF="$EXPERIMENT_DIR/../../environment.sif"

MLFLOW_ROOT_DIR="$( cd "$EXPERIMENT_DIR/../../.." && pwd )"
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
: "${MLFLOW_EXPERIMENT_NAME:=fsdp_baseline}"
: "${MLFLOW_RUN_GROUP:=${SLURM_JOB_NAME}-${SLURM_JOB_ID}}"



# Execute fine-tuning script
singularity exec -i --nv --env "HF_HOME=$HF_HOME,HF_DATASETS_CACHE=$HF_DATASETS_CACHE,HF_MODULES_CACHE=$HF_MODULES_CACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME,MLFLOW_URI=$MLFLOW_URI,MLFLOW_EXPERIMENT_NAME=$MLFLOW_EXPERIMENT_NAME,MLFLOW_RUN_GROUP=$MLFLOW_RUN_GROUP" $SIF python baseline.py

