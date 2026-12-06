#!/bin/bash
# Two-shell corrected targets: 2 arms x 2 learners x 3 budgets x 3 seeds = 36 one-core jobs (FNO: 2000 steps).
#SBATCH --job-name=wosbias_two
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-35%36
#SBATCH --output=logs/two_%A_%a.out
cd ~/anandkumar
ARMS=(two_1e-2 two_2e-2)
LEARNERS=(exact fno)
BUDGETS=(1e6 1e7 1e8)
i=$SLURM_ARRAY_TASK_ID
arm=${ARMS[$((i % 2))]}; L=${LEARNERS[$(((i / 2) % 2))]}; b=${BUDGETS[$(((i / 4) % 3))]}; s=$((i / 12))
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/train.py --learner $L --arm $arm --budget $b --seed $s --steps 2000
