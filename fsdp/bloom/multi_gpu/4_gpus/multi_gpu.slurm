#!/bin/bash
#SBATCH --job-name=F-B-4G1N
#SBATCH --output=logs/%x-%j.out
#SBATCH --gpus=4
#SBATCH --gpus-per-node=4
#SBATCH --ntasks=1
#SBATCH --tasks-per-node=1
#SBATCH --constraint=a100,4gpus
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00                	   # HH:MM:SS
#SBATCH --mem=64G	                   # Memory per node

source env_vars.sh

# Activate environment
module load cuda
module load singularity



export CUDA_VISIBLE_DEVICES=0,1,2,3

# Wandb online logging
# export WANDB_MODE=online
# export EXPERIMENT="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"
# export WANDB_DIR=${LOG_DIR}/$EXPERIMENT/wandb_runs
# mkdir -p $WANDB_DIR
# export WANDB_RUN_ID="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"
# export WANDB_NAME="${EXPERIMENT_NAME}_${SLURM_JOB_ID}"

# Export caching to user space
export HF_HOME=/ibex/user/$USER/.hf
# export TRANSFORMERS_CACHE=/ibex/user/$USER/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/ibex/user/$USER/.cache/huggingface/datasets
export HF_MODULES_CACHE=/ibex/user/$USER/.cache/huggingface/modules
export XDG_CACHE_HOME=/ibex/user/$USER/.cache
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME"

# Distributed setup
master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_ADDR=$master_addr
export MASTER_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')                                    
export WORLD_SIZE=4

EXPERIMENT_DIR="$(pwd)"
SIF="$EXPERIMENT_DIR/../../../environment.sif"

MLFLOW_ROOT_DIR="$( cd "$EXPERIMENT_DIR/../../../.." && pwd )"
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
: "${MLFLOW_EXPERIMENT_NAME:=fsdp_G4N1}"
: "${MLFLOW_RUN_GROUP:=${SLURM_JOB_NAME}-${SLURM_JOB_ID}}"


srun --nodes=1 --ntasks=1 --gpus="${SLURM_GPUS_PER_NODE}" --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
     singularity exec -i --nv --env "SLURM_GPUS_PER_NODE=$SLURM_GPUS_PER_NODE,MASTER_ADDR=$MASTER_ADDR,MASTER_PORT=$MASTER_PORT,HF_HOME=$HF_HOME,HF_DATASETS_CACHE=$HF_DATASETS_CACHE,HF_MODULES_CACHE=$HF_MODULES_CACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME,MLFLOW_URI=$MLFLOW_URI,MLFLOW_EXPERIMENT_NAME=$MLFLOW_EXPERIMENT_NAME,MLFLOW_RUN_GROUP=$MLFLOW_RUN_GROUP" $SIF \
     python -m torch.distributed.launch --use_env \
       --nproc_per_node="${SLURM_GPUS_PER_NODE}" \
       --rdzv_endpoint="${MASTER_ADDR}":"${MASTER_PORT}" \
       multi_gpu.py

