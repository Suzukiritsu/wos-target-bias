#!/bin/bash
# FNO sweep on Fab: 6 target types x 3 budgets x 3 seeds = 54 one-core jobs, at most 10 at a time, spot partition.
#SBATCH --job-name=wosbias
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-53%10
#SBATCH --output=logs/fno_%A_%a.out
cd ~/anandkumar
ARMS=(a_wosno b_fine shell_2e-2 c4 c25 d25)
BUDGETS=(1e6 1e7 1e8)
i=$SLURM_ARRAY_TASK_ID
arm=${ARMS[$((i % 6))]}; b=${BUDGETS[$(((i / 6) % 3))]}; s=$((i / 18))
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/train.py --learner fno --arm $arm --budget $b --seed $s --steps 2000
