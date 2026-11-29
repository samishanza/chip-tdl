#!/bin/bash
# v2 replication training on FarmShare (docs/research/2026-11-29-v2-replication-preregistration.md).
# Task 0 = platform check (P2 cell seed 0 on P2's splits); tasks 1-80 = option x model x seed (data/v2/tasks.json).
#SBATCH --job-name=chiptdl-v2
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-80%20
#SBATCH --output=data/v2/logs/%A_%a.out
cd /scratch/users/shasami/chip-tdl || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python -W ignore -m chiptdl.v2 train --task "$SLURM_ARRAY_TASK_ID"
