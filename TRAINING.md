# Training details (result 4 of the README; the FNO runs are preliminary)

Setup as in the README: two learners, equal budgets of walk steps (10⁶, 10⁷, 10⁸), three seeds each. The *exact
learner* has one weight per Fourier mode and radius; the *FNO* is `neuralop`'s FNO with 0.53M parameters, trained with
Adam (learning rate 2·10⁻³ with cosine decay, no weight decay) for 2000 steps of 16 instances on a fixed set of one-walk
targets, with 10% of the instances held out; the model at the end of training is reported. This is not how WoS-NO
trains (it caches fresh walks, 10 per point), so the FNO results below describe this setup, not WoS-NO's. Target
type (d) below is the 25-step closed targets plus a randomly truncated, reweighted continuation (Rhee and Glynn 2015),
which makes them unbiased; for the exact learner it adds nothing, since the closing is already unbiased at its fixed
point. Results are in
`results/train_summary.json` (one row per learner, target type and budget) and `results/train/`, `results/train_long/`.

- The FNO at 10⁸ walk steps (mean of three seeds): 1.99% for the bootstrapped 4-step targets, 2.42% for the
  corrected 0.01 shell (result 5), 2.62% for the same 0.01-shell walks without the correction, 2.71% for closing cut
  walks at 25 steps, 2.77% for (d), 3.06% for WoS-NO's rule, 3.07% for the 0.02 shell and 3.64% for the 10⁻⁵ shell.
  The bias adds to the network's own error in quadrature: for WoS-NO's rule the trained FNO is 2.79% from the
  mean-target operator, and √(2.79² + 1.25²) = 3.06%.
- The network's own error depends mostly on how many distinct instances the budget buys. Every run takes 2000 steps
  of 16 instances, so cheaper walks give more instances and fewer passes over them, and the FNO's distance from the
  mean-target operator grows with the number of passes: 1.99% at 1.3 passes (4-step targets), 2.1% at 1.7 (0.02
  shell), 2.4% at 2.1 (corrected 0.01 shell), 2.8% at 3.6 (WoS-NO's rule) and 3.6% at 5.7 (10⁻⁵ shell). It also grows
  with the targets' variance: 2.3% for the uncorrected 0.01 shell at the same 2.1 passes. So at equal
  compute the FNO ranks targets mainly by their cost per walk. Bias decides the order only between targets of equal
  cost, such as the 0.01 shell with and without the correction.
- At 10⁶ and 10⁷ steps the network overfits the few noisy targets: final test errors are above 100% at 10⁶ (one run
  of (d) diverged) and 9–110% at 10⁷, while stopping at the best validation loss gives 7–23%. So the FNOs are compared
  at 10⁸. For the targets closed with the operator's value, the validation loss cannot rank checkpoints at all,
  because its targets are built from the model's own values and it measures self-consistency. At 10⁸ steps it picked
  checkpoints 1,000–1,500 steps into training for those targets (8.1% for the 4-step ones instead of 2.0% at the end).
  Training five times longer (10,000 steps; WoS-NO's rule, the 10⁻⁵ shell, closing at 25 steps and the 0.02 shell;
  three seeds) on the same fixed targets made the FNO much worse: at 10⁸ walk steps the final models reach 4.6–44%,
  because they memorise the targets' noise, and even the best-validation checkpoints reach only 4.7–6.8%, against
  2.7–3.6% after 2000 steps.
