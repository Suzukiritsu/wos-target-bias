#!/bin/bash
# Longer FNO training (10,000 steps) for the budgets where a bias floor could show: 4 target types x 2 budgets x 3 seeds.
#SBATCH --job-name=wosbias_long
#SBATCH --partition=smallspot
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --array=0-23%20
#SBATCH --output=logs/fnolong_%A_%a.out
cd ~/anandkumar
ARMS=(a_wosno b_fine c25 shell_2e-2)
BUDGETS=(1e7 1e8)
i=$SLURM_ARRAY_TASK_ID
arm=${ARMS[$((i % 4))]}; b=${BUDGETS[$(((i / 4) % 2))]}; s=$((i / 8))
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/train.py --learner fno --arm $arm --budget $b --seed $s --steps 10000 --out results/train_long
