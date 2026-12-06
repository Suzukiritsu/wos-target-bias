#!/bin/bash
#SBATCH --job-name=wosbias_ctl
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=logs/ctl_%A_%a.out
# Control for result 5: the FNO trained on the same 0.01-shell walks without the two-shell correction.
cd ~/anandkumar
BUDGETS=(1e7 1e8)
i=$SLURM_ARRAY_TASK_ID
b=${BUDGETS[$((i % 2))]}; s=$((i / 2))
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/train.py --learner fno --arm shell_1e-2 --budget $b --seed $s --steps 2000
