#!/bin/bash
#SBATCH --job-name=2ZO-4G2N                                      # SLURM job name
#SBATCH --nodes=2                                                # Number of nodes to allocate
#SBATCH --ntasks=2                                               # Number of tasks
#SBATCH --ntasks-per-node=1                                      # 2 tasks (process) per node
#SBATCH --cpus-per-task=8                                        # Number of CPU cores per task
#SBATCH --gpus-per-node=2                                        # 2 GPU per node
#SBATCH --mem=32G                                                # Memory per node
#SBATCH --constraint=a100,4gpus                                  # Request specific GPU Node (A100)
#SBATCH --time=01:00:00                                          # Maximum runtime (HH:MM:SS)
#SBATCH --output=log/%x-%j.out                                   # Standard output log (%x=job name, %j=job ID)

# ------------------------------
# Resolve directory paths
# ------------------------------
SCRIPT_DIR=$(pwd)

cd "$SCRIPT_DIR/../../.."   # → Go to project root: Dist-DL-training/deepspeed
SIF="${SCRIPT_DIR}/../../../environment.sif"

ROOT_DIR=$(pwd)

JOB_ID=${SLURM_JOB_ID:-manual}
EXPERIMENT_DIR="$SCRIPT_DIR"

# Log directories (all adjacent to SLURM script)
LOG_OUT_DIR="$EXPERIMENT_DIR/log"
mkdir -p "$LOG_OUT_DIR"

export HF_HOME=/ibex/user/$USER/.hf
export TRANSFORMERS_CACHE=/ibex/user/$USER/.cache/huggingface/transformers
export HF_DATASETS_CACHE=/ibex/user/$USER/.cache/huggingface/datasets
export HF_MODULES_CACHE=/ibex/user/$USER/.cache/huggingface/modules
export XDG_CACHE_HOME=/ibex/user/$USER/.cache
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$HF_MODULES_CACHE" "$XDG_CACHE_HOME"

MLFLOW_ROOT_DIR="$( cd "$SCRIPT_DIR/../../../.." && pwd )"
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
module load singularity
module load cuda

# ----------------------------
# Discover participating nodes
# ----------------------------
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")         # Get list of hostnames in this job
nodes_array=($nodes)                                           # Split the list into a Bash array
echo "Node IDs of participating nodes: ${nodes_array[*]}"      # Print out the node hostnames

# -----------------------------------------
# Determine MASTER node IP and open port
# -----------------------------------------
head_node="${nodes_array[0]}"                                           # Choose the first node as the master
echo "Head node hostname: ${head_node}"
master_ip=$(srun -n1 -N1 -w ${head_node} hostname -I | cut -d " " -f2)  # Fetch the IP address of the head node
master_port=$(python -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')  # Find a free TCP port dynamically
echo "Master endpoint: ${master_ip}:${master_port}"

# ----------------------------
# Launch one process per node
# ----------------------------
for (( i=0; i<${SLURM_NNODES}; i++ )); do
    srun -N1 -n1 \
         -c ${SLURM_CPUS_PER_TASK} \
         --gpus=${SLURM_GPUS_PER_NODE}\
         -w ${nodes_array[$i]} \
        singularity exec -i --nv --env "ROOT_DIR=$ROOT_DIR,SLURM_JOB_NUM_NODES=$SLURM_JOB_NUM_NODES,SLURM_GPUS_PER_NODE=$SLURM_GPUS_PER_NODE,i=$i,master_ip=$master_ip,master_port=$master_port,SCRIPT_DIR=$SCRIPT_DIR,EXPERIMENT_DIR=$EXPERIMENT_DIR,LOG_OUT_DIR=$LOG_OUT_DIR,HF_HOME=$HF_HOME,TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE,HF_DATASETS_CACHE=$HF_DATASETS_CACHE,HF_MODULES_CACHE=$HF_MODULES_CACHE,XDG_CACHE_HOME=$XDG_CACHE_HOME" $SIF \
       	python -m torch.distributed.run \
            --nnodes=$SLURM_JOB_NUM_NODES \
            --nproc_per_node=$SLURM_GPUS_PER_NODE \
            --node_rank=$i \
            --rdzv_endpoint=$master_ip:$master_port \
            scripts/train_multi_nodes.py --deepspeed $ROOT_DIR/ds_configs/zero2_cpu_offload_pinned_memory.json --mlflow_uri $MLFLOW_URI --mlflow_experiment $MLFLOW_EXPERIMENT_NAME &
done

wait   # Wait for all backgrounded tasks to complete

