#!/bin/bash
# All FNO runs with the final-model protocol: 8 target types x 3 budgets x 3 seeds = 72 one-core jobs (2000 steps).
#SBATCH --job-name=wosbias_fno
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-71%44
#SBATCH --output=logs/fno2_%A_%a.out
cd ~/anandkumar
ARMS=(a_wosno b_fine c25 c4 d25 shell_2e-2 two_1e-2 two_2e-2)
BUDGETS=(1e6 1e7 1e8)
i=$SLURM_ARRAY_TASK_ID
arm=${ARMS[$((i % 8))]}; b=${BUDGETS[$(((i / 8) % 3))]}; s=$((i / 24))
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/train.py --learner fno --arm $arm --budget $b --seed $s --steps 2000
