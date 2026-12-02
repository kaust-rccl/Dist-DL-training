#!/bin/bash
#SBATCH --job-name=F-B-16G8N
#SBATCH --output=logs/%x-%j.out
#SBATCH --gpus=16
#SBATCH --gpus-per-node=2
#SBATCH --ntasks=8
#SBATCH --tasks-per-node=1
#SBATCH --constraint=a100,4gpus
#SBATCH --cpus-per-task=8		      # CPU cores per process
#SBATCH --time=00:30:00	                      # HH:MM:SS
#SBATCH --mem=64G		                      # Memory per node

source env_vars.sh

# Activate your virtual environment
# module load dl-workshops fsdp
module load cuda
module load singularity


export CUDA_VISIBLE_DEVICES=0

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
: "${MLFLOW_EXPERIMENT_NAME:=fsdp_G16N8}"
: "${MLFLOW_RUN_GROUP:=${SLURM_JOB_NAME}-${SLURM_JOB_ID}}"

# Distributed setup
echo "Initializing distributed backend"

nodes_array=($(scontrol show hostnames "$SLURM_NODELIST"))   # ordered list :contentReference[oaicite:0]{index=0}
export MASTER_ADDR=${nodes_array[0]}                         # first node is master
export MASTER_PORT=$(python - <<'PY'
import socket
s = socket.socket()          # open socket
s.bind(('', 0))              # bind to ephemeral port
print(s.getsockname()[1])    # emit port number
s.close()
PY
)

echo "Master ↦ ${MASTER_ADDR}:${MASTER_PORT}"
export WORLD_SIZE=$(( ${#nodes_array[@]} * 1 ))

# Avoid CPU over-subscription inside every rank
export OMP_NUM_THREADS=1

for (( i=0; i<${SLURM_JOB_NUM_NODES}; i++ )); do
    srun --nodes=1 --ntasks=1 \
         --gpus=${SLURM_GPUS_PER_NODE} \
         --cpus-per-task=${SLURM_CPUS_PER_TASK} \
         -w ${nodes_array[$i]} \
         singularity exec -i --nv --env "SLURM_GPUS_PER_NODE=$SLURM_GPUS_PER_NODE,SLURM_JOB_NUM_NODES=$SLURM_JOB_NUM_NODES,MASTER_ADDR=$MASTER_ADDR,MASTER_PORT=$MASTER_PORT,i=$i,HF_HOME=$HF_HOME,HF_DATASETS_CACHE=$HF_DATASETS_CACHE,HF_MODULES_CACHE=$HF_MODULES_CACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME,MLFLOW_URI=$MLFLOW_URI,MLFLOW_EXPERIMENT_NAME=$MLFLOW_EXPERIMENT_NAME,MLFLOW_RUN_GROUP=$MLFLOW_RUN_GROUP" $SIF \
	 python -m torch.distributed.launch --use_env \
            --nproc_per_node=${SLURM_GPUS_PER_NODE} \
            --nnodes=${SLURM_JOB_NUM_NODES} --node_rank=${i} \
            --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
            multi_node.py &
done
wait


