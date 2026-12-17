#!/bin/bash
#SBATCH --job-name=ddpg_test
#SBATCH --partition=test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:15:00
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

IMAGE="$HOME/containers/rl.sif"
PROJECT="$SLURM_SUBMIT_DIR"
singularity run --bind "$PROJECT:/mnt" \
  --pwd /mnt "$IMAGE" python3 -u DDPG.py -m 200 -s 1