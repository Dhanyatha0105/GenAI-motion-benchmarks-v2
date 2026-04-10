#!/bin/bash
#SBATCH --job-name=vlm_alignment_eval    # A meaningful name for the queue
#SBATCH --account=project_2026           # Placeholder for your research group account
#SBATCH --partition=gpu                  # Request the GPU partition for VLMs
#SBATCH --ntasks=1                       # Number of tasks
#SBATCH --cpus-per-task=4                # CPU cores for data loading
#SBATCH --mem=32G                        # Memory (RAM) requirement
#SBATCH --gpus=1                         # Request 1 GPU (Standard for VLM inference)
#SBATCH --time=04:00:00                  # 4-hour limit to allow for large datasets
#SBATCH --output=logs/eval_%j.log        # Save logs with Job ID (%j)

# Load HPC pre-configured modules
module load scicomp-python-env           # Standard Scientific Python stack
module load cuda/12.2.1                  # Ensure CUDA is available for the VLM

# Run the benchmark
# Use srun to initiate the job step within the cluster node
srun python3 src/scale/hpc_benchmarker.py --dataset data/raw/onestop_motion/