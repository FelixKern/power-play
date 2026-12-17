#!/bin/bash
#SBATCH --job-name=gpu_test
#SBATCH --partition=test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --gres=gpu:2080ti:1
#SBATCH --time=00:05:00
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

IMAGE="$HOME/containers/rl.sif"
PROJECT="$SLURM_SUBMIT_DIR"
singularity run --nv --bind "$PROJECT:/mnt" \
  --pwd /mnt "$IMAGE" python3 -u gpu_test.py