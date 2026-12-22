#!/bin/bash
# Origin: generated with Claude Code (claude-opus-5-5), see README.md -> "AI usage".
#
# Train any algorithm for several seeds as a Slurm array job. Run from the repo root:
#
#   mkdir -p runs/slurm     (once; without it Slurm drops the job silently)
#   sbatch --array=1-3 cluster/train.sbatch ddpg.train --env Pendulum-v1
#
# Quick test of new code (test partition: max 15 min, starts fast, free for fairshare).
# Never test on the login node:
#   sbatch --partition=test --time=00:10:00 --array=0 --job-name=smoke \
#       cluster/train.sbatch ddpg.train --total-steps 3000 --experiment smoke
#
# The first argument is the Python module, all others are passed on to it.
# Each array task gets its own seed: --seed $SLURM_ARRAY_TASK_ID.
# Override any #SBATCH line on the command line, e.g. sbatch --time=12:00:00 ...
# For a GPU add  --gres=gpu:2080ti:1  to sbatch and  --nv  to "singularity run".
# Not 1080ti: the container's PyTorch is built for sm_75 and newer (2080ti, A4000).
#
#SBATCH --job-name=rl-train
#SBATCH --partition=day
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/%x.%A_%a.out

MODULE="$1"
shift
IMAGE="$HOME/containers/rl.sif"

singularity run --bind "$SLURM_SUBMIT_DIR:/mnt" --pwd /mnt "$IMAGE" \
    python3 -u -m "$MODULE" "$@" --seed "${SLURM_ARRAY_TASK_ID:-0}"
