#!/bin/zsh
# Exact-learner sweep (restartable: skips runs whose summary exists). Run from the probe root.
cd "$(dirname "$0")/.."
for B in 1e6 1e7 1e8; do for S in 0 1 2; do
  for ARM in a_wosno a_wosno_zero b_fine shell_1e-2 shell_2e-2 c4 c25 d25; do
    stem="exact_${ARM}_$(python3 -c "print(f'{int(float(\"$B\")):.0e}'.replace('+',''))")_s${S}"
    [ -f results/train/$stem.json ] && continue
    OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python src/train.py --learner exact --arm $ARM --budget $B --seed $S >> logs/sweep_exact.log 2>&1
  done
done; done
echo SWEEP_DONE >> logs/sweep_exact.log
