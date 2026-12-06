# How biased are walk-on-spheres training targets?

Neural operators can be trained without a PDE solver, on targets produced by Monte Carlo walks: walk on spheres in
[WoS-NO](https://arxiv.org/abs/2603.01193) and [Neural WoS](https://arxiv.org/abs/2406.03494), particle transport in
[PTNO](https://arxiv.org/abs/2609.40090), walk on stars in [Planning under Noise](https://arxiv.org/abs/2610.28623).
Such targets are noisy but nearly unbiased, and noise averages out over training instances while bias does not.
The walks are biased in two ways: they stop in a thin shell of width ε near the boundary, and they are cut after a
fixed number of steps. WoS-NO notes that early termination "adds a non-zero bias to the estimate", and Planning under
Noise bounds the shell's part by C_Ψ·ε (its eq. 38). I asked how large the bias is, and how much of an operator's
error it explains. The question matters because WoS-NO caches walks across epochs, so the targets' noise shrinks as
training goes on while their bias stays.

I looked at Laplace's equation in the unit disk, where every solution is known exactly. The main points: the bias can be predicted before it is measured (results 1 and 2); at WoS-NO's 2D
settings it comes mostly from the step cap, not the shell (result 3); and the shell's part can be removed without
extra walk steps by extrapolating in ε along each walk (result 5).

## Results

**1. The shell's bias in closed form.** I showed that, to first order in ε, the mean target of walk on spheres is

  u + c·ε·w,  where w is the harmonic function whose boundary values are the outward normal derivative of u,

assuming that, as ε → 0, the stopping depth becomes independent of where the walk exits (the simulations below
support this). For walks with maximal spheres, c is a constant that
depends only on the dimension: **c = 0.33993 in 2D**, with 1/3 < c < 1 − 2/π, and **c = 1/2 exactly in 3D**. In words,
to first order the walk solves the problem on a domain whose boundary has moved inward by c·ε.
In the disk, boundary data cos kθ give w = k·u, so **every Fourier mode k of the targets is inflated by the factor
1 + c·k·ε**. The bias grows linearly with frequency, and it acts as a per-mode multiplier: any learner that fits
the targets' mean learns this biased operator rather than the true one. For walk on spheres with maximal spheres
near a smooth boundary, this is the leading term of the shell error that Planning under Noise bounds by C_Ψ·ε (its
eq. 38): about c·ε times the normal derivative, with its sign. It covers only that simplest case. Their estimator is
walk on stars, with reflecting obstacles, screening and a minimum step radius, in up to four dimensions, and c is
computed here only in 2D and 3D.

The formula is first order: in the disk, for plain spheres, it is accurate to (kε)² in absolute terms at every
radius r ≥ 0.5 checked, but not relative to r^k deep inside the disk, where r^k is tiny (result 2). Shrinking
the spheres changes the constant: WoS-NO's 2D code shrinks its first 11 spheres to 99%, which gives about 0.4, and
its 3D configuration shrinks every sphere, which gives 0.525 (I simulated the flat-boundary chain for both).

Where c comes from: near the boundary the walk's height above it is a one-dimensional chain, h' = h(1 + sin φ) in 2D,
and c·ε is the mean height at which that chain first drops below ε (the stopping depth), for a walk that starts far
away. I showed that in this chain, given the height tε before the last step, the mean stopping depth is m(t)·ε, where
m(1) = 1 − 2/π and m(t) decreases to 1/3; this gives the bounds. The exact value, 0.33993, follows from Spitzer's identity for random
walks (to which an AI model pointed me), applied to the overshoot of the random walk log h_n below log ε:
c = exp(−Σ_{n≥1} E[min(P_n, 1)]/n) / log 2, where P_n is a product of n independent copies of 1 + sin φ. Treating a
stopping error as a boundary shift equal to a mean overshoot is a classical idea (Siegmund 1979; Broadie, Glasserman
and Kou 1997); what is new here is the walk-on-spheres chain and its constant. In 3D the height after a step is uniform on [0, 2h] (Archimedes), and I
showed that the stopping depth is then uniform on [0, ε), so c = 1/2. I checked this in the unit
ball (`src/check_3d.py`, 8·10⁶ walks): at ε = 0.02, harmonic polynomials of degree 1, 2, 3 come out inflated by
1.0099 ± 0.0003, 1.019 ± 0.003 and 1.030 ± 0.001, against 1 + ℓε/2 = 1.01, 1.02, 1.03.

Earlier work fits this. Mascagni and Hwang (2003) found that an ε-shell makes a unit sphere's capacitance look like
that of a sphere of radius 1 + ε/2, and modelled the shell as moving the boundary by kε with an undetermined
constant 0 < k < 1; c = 1/2 is that constant in 3D. Ho and Owen (2026) write that "the present understanding of the bias in WoS is less well developed than the
convergence time". I found no earlier statement of the 2D constant, the bounds or the frequency form in the recent
literature; I have not been able to check the classical monographs (Ermakov, Nekrutkin and Sipin 1989; Sabelfeld
1991; Milstein and Tretyakov 2004), which may contain it.

Short proofs: [PROOFS.md](PROOFS.md#result-1-the-shell-moves-the-boundary-inward).

![Mean target divided by the exact value, against Fourier mode k, for walks started at radius 0.969](figures/fig1_inflation.png)

**2. A deterministic prediction, cap included.** I showed that the walk's distance to the centre of the disk is itself
a one-dimensional Markov chain and that the angle it turns in one step depends only on that step, so the mean target of
every Fourier mode at every radius satisfies a one-dimensional recursion that needs no random numbers, with or without
a step cap. The code (`src/exact_bias.py`) extends it to shrunk spheres and to other rules for cut walks, and evaluates
it by quadrature and splines, accurate well below the Monte Carlo error. Checked against 4·10⁶ simulated walks per
radius for 7 rules, 9 modes and 16 radii, it agrees everywhere within Monte Carlo error. Where kε is not
small, the first-order formula fails deep inside the disk (for ε = 0.02, mode 8, radius 0.28, the mean target is
−0.0040 against an exact value of 0.00004): walks that jump from the interior straight into the shell land on an arc
where depth and angle are correlated. The recursion captures this; the first-order formula does not.

Short proofs: [PROOFS.md](PROOFS.md#result-2-the-one-dimensional-recursion).

**3. At WoS-NO's 2D settings, the step cap sets the bias, not the shell.** I then looked at WoS-NO's own settings.
Its 2D configuration
(`configs/solver/wos2d.yaml`) sets a shell of 10⁻³, `maxWalkLength: 25` and `setpsBeforeUsingMaximalSpheres: 10`.
The 2D training calls zombie's walk on stars with gradient estimates, whose first step is taken outside the step
counter, so in effect a walk may take 26 steps, the first 11 spheres are shrunk to 99%, and walks still outside the
shell are left out of the average (`walk_on_stars.h`, `estimateSolutionAndGradient`). For WoS-NO's boundary data in
the unit disk, without its source term or its star-shaped domains, this rule gives:
- 1.7–2.8% of walks are cut, depending on the starting radius;
- dropping them inflates mode 1 by 0.5–1.3% and mode 2 by 0.8–2.0% (starting radius ≥ 0.4; nearer the centre the
  relative change is larger, but it stays below 1.1% of the mode's boundary amplitude everywhere), while the shell
  alone inflates them by only 0.04% and 0.08%. The reason: with a fraction q of walks cut, the kept walks' mean of
  mode k is, apart from the shell's small bias, (1 − qκ)/(1 − q) times its true value, where κ is the share of the
  mode that the cut walks still carry. κ = 1 for the constant mode, and here, for mode 1 at radius 0.47, κ ≈ 0.55
  (for short caps and starts near the centre κ can exceed 1, so the sign is not fixed in general);
- for data of degree 8 the targets' bias is 1.25% in relative L2, against 0.14% for the same walks without the cap;
- removing the cap would cost 1.4% more walk steps (10.05 instead of 9.91 per walk);
- for WoS-NO's boundary data (degree 2, §4.1 of the paper), the bias contributes a mean squared error of 2.3·10⁻⁶,
  against the reported 8.2·10⁻⁴, which I read as a mean squared error, as Table 1 labels it. The unit disk is a best
  case (convex, no source term), and the reported error is measured against FEniCS on star-shaped domains, so this is
  an order-of-magnitude comparison. So the error level that WoS-NO reaches with 1 to 1000 walks per point (their
  Figure 7) is not set by target bias;
- I also tried scoring cut walks 0 instead (what zombie's walk-on-spheres solver does without a callback; no WoS-NO
  2D path runs this): the constant mode would be deflated by 1.7–2.8% and the bias alone would
  contribute a mean squared error of 2.3·10⁻⁴.

Short proofs: [PROOFS.md](PROOFS.md#result-3-when-leaving-out-cut-walks-inflates-a-mode).

**4. Operators trained on these targets.** To see whether the bias matters once an operator is trained, I trained
two learners at equal budgets of walk steps (10⁶, 10⁷, 10⁸; three seeds) on several kinds of targets: (a) WoS-NO's 2D rule; (b) a shell of 10⁻⁵ with no cap, nearly unbiased;
(c) walks cut after m steps and closed with the operator's own current value, as in Neural WoS (Nam et al. 2024),
neural caches (Li, Yang, Deng et al. 2023) and Planning under Noise (here m = 4, and m = 25, WoS-NO's cap; these
walks use maximal spheres, about 9.0 steps per walk against 9.9 for WoS-NO's rule; closing a walk also costs one
evaluation of the operator, which the step budget does not count); and plain coarse shells of 0.01 and 0.02.
The *exact learner* has one weight per Fourier mode and radius, so it can represent the true operator and its only
errors are the targets' noise and bias; its results are a check of the prediction rather than a finding about
operator learning. The *FNO* is `neuralop`'s FNO with 0.53M parameters (width 40, 8 × 18 Fourier modes, 4 layers) on
a 16 × 64 polar grid. It is trained with Adam (learning rate 2·10⁻³ with cosine decay, no weight decay) for 2000
steps of 16 instances, whatever the budget, on a fixed set of one-walk targets, with 10% of the instances held out
for validation; the model at the end of training is reported.

![Test error against the walk-step budget, with the predicted bias floors](figures/fig2_budget.png)

- With the exact learner the error behaves as predicted: squared test error = (predicted bias floor)² + noise², where
  the noise is the trained operator's distance to the mean-target operator. WoS-NO's rule at 10⁸ steps: 1.40%
  measured, √(1.25² + 0.61²) = 1.39% predicted from its parts. The 0.02 shell: 2.33% against √(2.29² + 0.39²) =
  2.32%. The fine shell has no floor and keeps improving (0.69% at 10⁸ steps), although each of its walks takes
  15.6 steps instead of 9.9.
- Closing cut walks with the operator's own value instead of dropping them (c, m = 25) removes the cap's bias with
  no extra walk steps (the learner is refitted a few times): 0.57% against 1.40% at 10⁸ steps, and lower at every
  budget (its walks are also slightly cheaper, see above). The
  bootstrapped 4-step targets give the lowest error at every budget (0.31% at 10⁸): each target costs fewer steps,
  and each closing uses the operator's value, which already averages many earlier walks.
- A small FNO trained the same way is dominated by its own error, which in this setup (a fixed 2000 training steps on
  fixed one-walk targets) depends mostly on how many distinct instances the budget buys. These runs are preliminary and
  are reported in [TRAINING.md](TRAINING.md).

**5. Removing the shell's bias without extra walk steps.** To remove the shell's bias, I applied Hwang's idea (2004)
of extrapolating walk-on-spheres estimates to zero shell width along each walk. To
first order the bias is c·ε·w for every shell width, so extrapolating in ε (Richardson extrapolation) cancels it, and
one walk can supply both widths. Run the walk to the
ε shell as usual, and also note where it first came within 2ε; that happens on the way, so it costs no extra steps.
Let x_ε be the boundary point nearest to where the walk stops, and x_2ε the one nearest to where it first came
within 2ε. The corrected target is 2·g(x_ε) − g(x_2ε). With maximal spheres and no cap, the walk up to its first
visit within 2ε is exactly a walk with a 2ε shell, so the corrected target's mean is exactly 2·T(ε) − T(2ε), where
T(ε) is the mean target with shell ε. The same recursion predicts it, and simulation agrees within Monte Carlo
error. The argument needs the walk to start outside the 2ε shell, no cap, and
the same kind of step near both shells. WoS-NO's 2D rule caps its walks and shrinks only its first 11 spheres, so
there the correction would remove only part of the shell's bias, and none of the cap's.

For ε = 0.01 the predicted bias floor falls from 1.14% to 0.11%. That is the floor of a plain 10⁻³ shell (0.113%),
but each target costs 5.7 steps per walk instead of 9.0, which is 37% fewer. A walk's cost grows only like log(1/ε),
here by about 3.3 steps per factor of 10, so savings of this size are what to expect. The price is variance: the
corrected targets have about 7% more variance than the uncorrected ones on the same walks, and up to 40% more at the
outermost ring.

Trained on the corrected targets, the exact learner reaches 0.47% at 10⁸ walk steps, against 1.22% on the same walks
without the correction, and 1.54% at 10⁷ (1.79% uncorrected). At 10⁷ and 10⁸ steps this is the lowest error of all
direct targets, that is, all targets not closed with the operator's value: WoS-NO's rule gives 1.40% and 2.28%, the
10⁻⁵ shell 0.69% and 2.48%. At 10⁶ steps the extra variance costs more than the removed bias (4.64% against 4.43%
uncorrected). The FNO gains less: 2.42% against 2.62% on the same walks without the correction at 10⁸ steps
(lower in each of the three seeds), because its own error dominates (result 4).

The cancellation fails when the walk starts inside the 2ε shell. At ε = 0.02 the outermost grid ring does, so its
"first visit within 2ε" is the starting point itself and the correction overshoots: the predicted floor is 5.35%,
against 2.29% uncorrected. The other radii are fine: with that one ring exact, the floor would be 0.37%. A
coefficient that depends on the start distance would fix this; I have not tried it.

Extrapolating walk-on-spheres estimates to zero shell width is not new. Hwang (2004, "Extrapolation technique in the
'walk on spheres' method for the capacitance of a unit cube", J. Korean Phys. Soc. 44) did it for the capacitance of
the unit cube, using that the shell error is linear in ε. Booth (1982, J. Comput. Phys. 47) recorded one walk at two
shell widths, ε and ε/10, to estimate the shell error. Here the extrapolation is
applied to each single-walk training target, at no extra cost, and the bias that remains can be predicted.

## What this means for the question

Target bias is predictable, so it can be budgeted like noise: the shell adds about c·k·ε to mode k (exactly
computable in the disk, to first order elsewhere), and the cap adds what the one-dimensional chain says (in the
disk; elsewhere it has to be simulated). At WoS-NO's 2D settings both are small next to the reported errors, and
the cap term dominates. It would go if cut walks were closed with the operator's value (WoS-NO's binding already
has the hook, `py_gino_fn`, which the 2D dataset does not pass), or if the cap were lifted, for 1.4% more steps. This
matters once more walks per point push the targets' noise below their bias.
Because the shell's bias is linear in ε, it can also be removed by extrapolation along each walk, which lets the
shell, and so the cost of each target, grow: for the exact learner the corrected 0.01 shell gave the lowest error of
all direct targets at 10⁷ and 10⁸ walk steps. The best targets at equal compute, for both learners, were short walks
closed with the operator's own value.

The next step I would take is Planning under Noise's walk-on-stars estimator, which has all three ingredients: it stops in
a shell, caps the walk at a horizon and closes capped walks with the network's value. In the disk, 4-step walks
closed with the operator's value did best at equal compute. In Planning under Noise's Table 3, which holds the number
of epochs fixed rather than the compute, 10-step walks did worst (local-search success 51.89%, against 69.69% at 400
steps). A summer project could find what sets the best horizon at a fixed walk budget, starting with how much of each
label comes from walks that reach the horizon and how far the network's value there is from the truth, and then
look at the shell (with the correction above) and at the minimum step radius, whose error the paper leaves "of
unknown sign".

## Scope and limits

- Only the unit disk with polynomial boundary data of degree ≤ 8 and no source term. WoS-NO's domains are
  star-shaped and its problems have source terms (dropping cut walks also biases the source term, not measured
  here); the first-order formula covers smooth domains, but the numbers in result 3 are for the disk.
- The first-order formula rests on a model: it assumes that, as ε → 0, the stopping depth becomes independent of
  where the walk exits. This is checked numerically in the disk, not proved.
- The FNO is small, trained on one CPU core for a fixed 2000 steps on fixed one-walk targets; with fresh walks each
  epoch and caching, as WoS-NO does, it may reach lower errors, which would make the bias floors matter sooner.
- The equal-budget comparisons count walk steps only. Targets closed with the operator's value also cost one
  evaluation of the operator for each closed walk.
- One walk per grid point per instance; WoS-NO uses 10 walks per point (5 antithetic pairs) and caches walks across
  epochs. Neither changes a target's mean, so neither changes the bias floors.
- Three seeds per setting.

## How to check

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python verify.py          # independent checker, written from PROBLEM.md alone; prints ALL PASS
```

To reproduce: `src/constant_c.py` (the constant), `src/predict.py` (exact predictions),
`src/measure_bias.py RULE` (Monte Carlo), `src/compare.py`, `src/bias_floor.py`, then the training runs
(`src/sweep_exact.sh`, and on a Slurm cluster `src/fno_all.sbatch`, `src/two_sweep.sbatch`, `src/control.sbatch`,
`src/fno_long.sbatch`), `src/analyze_train.py` and `src/figures.py`. `PROBLEM.md` states every definition and claim.

## Tools

Code written and run with Claude Code; the independent checker `verify.py` was written by a separate Claude Code
session, from `PROBLEM.md` alone. An AI model I discussed the problem with pointed me to Spitzer's identity and to
Hwang's (2004) extrapolation, both applied here, and suggested the decoupling assumption of result 1.
