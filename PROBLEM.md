# Problem: the bias of walk-on-spheres training targets, predicted before it is measured

This file states exactly what the probe studies and which claims an independent checker (`verify.py`) must
confirm. It is written so that the checker can be built from this file alone, without the probe's code.

## 1. Sources, quoted

**WS-NO / WoS-NO** (the group's paper): H. Viswanath, H. C. Nam, X. Deng, J. Berner, A. Anandkumar, A. Bera,
*Operator Learning Using Weak Supervision from Walk-on-Spheres*, arXiv:2603.01193v2.

- §3.2: "Following [38], we generate unbiased high-variance weak supervision with WoS over a small number of
  trajectories L ≤ 10. [...] In practice however, we leverage early termination and caching over walks to accelerate
  WoS solver. This adds a non-zero bias to the estimate."
- §4.1 (2D Poisson family): "The boundary term is a periodic function defined in the polar-coordinate system as
  follows g(x) = b0 + b1 cos(θ) + b2 sin(θ) + b3 cos(2θ) + b4 sin(2θ), where b0:4 ∼ U(−1, 1)." (In the code,
  `src/pde/poisson_2d.py`, `dirichlet_boundary`, b1–b4 are divided by 4.) The domains are star-shaped,
  r0(θ) = 1 + c1 cos 4θ + c2 cos 8θ (`sample_boundary_points`), with a Gaussian source term.
- Table 1: WoS-NO "AVERAGE MSE ERROR ±Std" 8.2e−4 ± 5.4e−4 (20,000 training steps, 1000 unseen
  parameterizations). Table 3 (Appendix F.1): test "L2 Err" 8.2e−4 without control variates, 8.35e−4 with.
- Appendix F.2 and Figure 7: trained with L = 1, 10, 100, 1000 trajectories, "Asymptotically, neural operators
  converge to a similar level of errors regardless of the fidelity of the stochastic estimation."

**WoS-NO code**: github.com/neuraloperator/WoS-NO, commit d17dfce (11 Nov 2026).

- `configs/solver/wos2d.yaml`: `solverType: "wost"`, `maxWalkLength: 25`, `epsilonShell: 0.001`,
  `minStarRadius: 0.001`, `setpsBeforeUsingMaximalSpheres: 10`, `nWalks: 10`, `ignoreNeumann: true`.
  (`configs/solver/wos3d.yaml`: `maxWalkLength: 1024`, `epsilonShell: 0.01`.)
- Which code path runs: the README's 2D command trains with `dataset=linear_poisson2d solver=wos2d`;
  `src/datasets/linear_poisson_2d.py` calls `self.wos_solver.solve(...)` without `py_gino_fn`, which calls
  `zombie_bindings.wost(...)`, i.e. `runWalkOnStars_sampled` in `bindings/zombie/demo/demo.cpp` (lines 195–294).
  That function requests `EstimationQuantity::SolutionAndGradient` (lines 260–262), so walks run through
  `estimateSolutionAndGradient` in `bindings/zombie/include/zombie/point_estimation/walk_on_stars.h`
  (lines 811–962), not `estimateSolution`. There: the first step has radius
  `RADIUS_SHRINK_PERCENTAGE*boundaryDist` (line 832; line 10 `#define RADIUS_SHRINK_PERCENTAGE 0.99f`), is taken
  outside `walk()` with stratified, antithetic directions (lines 867–918), and does not increment `walkLength`;
  `walk()` is then called with `walkLength = 0` (lines 925–926). Inside `walk()` the loop runs
  `while (dirichletDist > walkSettings.epsilonShell)` (line 361); while `walkLength < stepsBeforeUsingMaximalSpheres`
  the radius is `max(RADIUS_SHRINK_PERCENTAGE*starRadius, minStarRadius)` (lines 385–393; with no Neumann boundary
  `starRadius` is the distance to the boundary), afterwards the distance itself; after each step
  `state.walkLength++` (line 525) and `if (state.walkLength > walkSettings.maxWalkLength) ... return
  WalkCompletionCode::ExceededMaxWalkLength;` (lines 526–532), tested before the new distance is computed. A walk
  that ends with `ExceededMaxWalkLength` and no terminal-contribution callback is not added to the statistics
  (lines 928–959; `runWalkOnStars_sampled` passes no callback when `py_gino_fn` is None, demo.cpp lines 279–286),
  i.e. it is dropped from the average; a walk that reaches the shell returns the Dirichlet value at the
  projection of its position onto the boundary (`setTerminalContribution`, lines 547–557). Net effect: 11 shrunk
  steps (the first plus 10 inside `walk()`), positions x_1, …, x_26 tested against the shell, and a cut walk is
  abandoned after sampling a 27th step. (The other path, `estimateSolution`, lines 699–806, would give 10 shrunk
  steps and 25 tested positions.)
- `bindings/zombie_Laplace/include/zombie/point_estimation/walk_on_spheres.h`, `getTerminalContribution`
  (lines 268–292): without a callback, a walk that exceeds the maximum length returns 0 ("return 0 terminal
  contribution if ... walk exceeds max walk length") and stays in the average (lines 366–372). (zombie_Laplace steps
  with maximal spheres from the start; `a_wosno_zero` below borrows only its scoring of cut walks.)

**Planning under Noise** (the group's paper), arXiv:2610.28623v2, Appendix D.1, eq. (38): with shell width ε and true
continuation, ‖Ψ_{ε,K} − Ψ‖∞ ≤ C_Ψ ε, C_Ψ = sup ‖∇Ψ‖ (a bound, with no constant or sign for the leading term).

**Earlier work on the shell error.** M. Mascagni and C.-O. Hwang, *ε-Shell error analysis for "Walk On Spheres"
algorithms*, Math. Comput. Simul. 63 (2003) 93–104: the error is O(ε) in every example; "the computed capacitance of
the unit sphere we obtain with an ε-shell can be interpreted by assuming that we are actually computing the
capacitance of a sphere with an average radius of 1 + ε/2"; eqs. (32)–(37) model the error as a boundary moved by
kε along the normal, "k is a constant between 0 and 1", not determined. V. N. P. Ho and A. B. Owen,
*Randomized quasi-Monte Carlo for walk on spheres*, arXiv:2605.08483v2, §2.2: "The present understanding of the bias
in WoS is less well developed than the convergence time."

## 2. The setting of the probe

**Domain and data.** D is the unit disk. Boundary data are trigonometric polynomials of degree K = 8,
g(θ) = a_0 + Σ_{k=1}^{8} (a_k cos kθ + b_k sin kθ), all 17 coefficients independent and uniform on [−1, 1].
The solution of Laplace's equation with these data is u(r, θ) = a_0 + Σ_k r^k (a_k cos kθ + b_k sin kθ). This is
the WoS-NO family with c1 = c2 = 0 (a circular domain), no source term, and degree 8 instead of 2.

**Grid.** NR × NTH = 16 × 64 points: r_i = (i + ½)/16 for i = 0, …, 15 and θ_j = 2πj/64 for j = 0, …, 63.
Relative L2 error of a field v against u for one instance: sqrt(Σ_ij w_ij (v − u)² / Σ_ij w_ij u²) with area weights
w_ij = r_i. The reported error of an operator is the mean of this over the test instances.

**Walk on spheres with a rule.** A rule is (ε, s, n_s, N, cut). From a start point x_0 with |x_0| < 1:
for j = 0, 1, 2, …: let d_j = 1 − |x_j|. If d_j ≤ ε, stop (τ = j). If N is finite and j = N, the walk is
*cut*. Otherwise draw φ_j uniform on [0, 2π) independently and set
x_{j+1} = x_j + ρ_j (cos φ_j, sin φ_j) with ρ_j = s·d_j if j < n_s and ρ_j = d_j otherwise. (WoS-NO's code floors the
shrunk radius at 10⁻³, ρ_j = max(0.99 d_j, 0.001); this differs from s·d_j only for 0.001 < d_j < 0.00101 and is
ignored here.) For step budgets, a walk takes τ steps if it stops, and a cut walk costs N + 1 steps, because the code
samples one more step before it abandons the walk.
The walk's **output** for data g is g at the boundary point nearest to x_τ, i.e. g(arg x_τ). A cut walk is either
left out of every average (cut = drop) or outputs 0 (cut = zero). A walk started with d_0 ≤ ε outputs g(arg x_0).

Rules used (names as in the result files):

| name | ε | s | n_s | N | cut | meaning |
|---|---|---|---|---|---|---|
| `a_wosno` | 1e−3 | 0.99 | 11 | 26 | drop | WoS-NO's 2D rule as executed (`wos2d.yaml` + the gradient path of `walk_on_stars.h`) |
| `a_wosno_zero` | 1e−3 | 0.99 | 11 | 26 | zero | the same stepping, cut walks scored 0 as in `zombie_Laplace` |
| `wosno_nocap` | 1e−3 | 0.99 | 11 | ∞ | – | WoS-NO's stepping without the cap (the shell's bias alone) |
| `shell_1e-3` | 1e−3 | 1 | 0 | ∞ | – | plain shell 10⁻³, the shell of target types (c) and (d) |
| `b_fine` | 1e−5 | 1 | 0 | ∞ | – | a fine shell, no cap |
| `shell_1e-2` | 1e−2 | 1 | 0 | ∞ | – | coarse shell (WoS-NO's 3D value) |
| `shell_2e-2` | 2e−2 | 1 | 0 | ∞ | – | coarse shell |

**Mean target.** For a rule and k ≥ 0 let T_k(r) be the mean output for data g = cos kθ of walks started at
(r, 0) (for cut = drop, the mean over walks that are not cut). By rotation symmetry the mean output for data
cos kθ at (r, θ_0) is T_k(r) cos kθ_0, for sin kθ it is T_k(r) sin kθ_0, and the mean target of a whole data
function is a_0 T_0(r) + Σ_k T_k(r)(a_k cos kθ + b_k sin kθ). The exact value is u = r^k cos kθ, so the bias of
mode k is T_k(r) − r^k and the inflation ratio is T_k(r)/r^k.

**The constant c.** Near a flat boundary (the half-plane {y > 0}) the walk's height obeys h' = h(1 + sin φ). For
ε > 0 start at height h_0 and stop at the first height below ε; let δ be that final height.
c := lim_{h_0/ε→∞} E[δ]/ε. In 3D the height obeys h' = h(1 + cos ϑ) with cos ϑ uniform on [−1, 1].

## 3. Claims of the probe (each must be checked by `verify.py`)

C1. **The constant.** c_2D = 0.33993283 (to ±1e−8); c_3D = 1/2. For the 2D chain, conditional on the height h = tε
(t ≥ 1) just before the last step, the final height divided by ε has mean m(t), with m(1) = 1 − 2/π, m decreasing
in t and m(t) → 1/3 as t → ∞; hence 1/3 < c_2D < 1 − 2/π. In 3D the final height is uniform on [0, ε) whatever
the height before the last step. (Formula used by the probe for c, to be checked independently, not assumed:
c = exp(−Σ_{n≥1} E[min(P_n, 1)]/n) / |E log U|, P_n a product of n independent copies of U = h'/h.)

C2. **First-order formula.** For a plain shell (s = 1, no cap) and k ≥ 1, in absolute form:
|T_k(r) − r^k (1 + c_2D·k·ε)| ≤ (kε)² for every grid radius r ≥ 0.5. (Relative to r^k it is not small where r^k is
tiny, and for start points within a few ε of the boundary the stopping depth's mean depends on the start distance.)
Shrunk steps (s < 1) change the constant: with WoS-NO's 0.99 shrink the effective constant is about 0.4. In a
general smooth domain the leading term of the bias is c ε times the harmonic function whose boundary values are the
outward normal derivative of u (for the disk and data cos kθ that function is k r^k cos kθ); this general form is a
derivation, not checked beyond the disk.

C3. **Exact predictions.** `results/predictions.json` holds, for every rule above, every k = 0, …, 8 and every grid
radius r_i, the predicted mean target T_k(r_i) (key `mean_output[k][i]`) and the cut probability
(`p_cut[i]`), computed without random numbers from a one-dimensional recursion over the walk's distance to the
centre. Check: an independent Monte Carlo simulation of the rules in §2 agrees with every prediction it samples
within 4 standard errors, and with the probe's own measurements `results/measured_<rule>.json` (keys `mean[i][k]`,
`se[i][k]`, `p_cut[i]`, `steps[i]` = mean steps per walk) within 4 combined standard errors.

C4. **WoS-NO's 2D rule.** The numbers the README quotes for `a_wosno` and `a_wosno_zero` (cut probabilities and the
inflation of modes k = 1, 2 at stated radii) match C3 and an independent simulation.

C5. **Operator learning** (section 4 below): every error the README reports is recomputed from the saved test
predictions and the exact solution, and the exact learner's fitted weights are compared with C3.

## 4. The operator-learning experiment

**Budget.** A training set for a rule and budget B (total walk steps) is built instance by instance: draw the 17
coefficients, run one walk from each of the 1024 grid points, and record each point's output (the target); stop
adding instances when the total number of steps reaches B. Budgets B = 1e6, 1e7, 1e8; seeds 0, 1, 2. Test set:
256 instances from a fixed seed, scored against the exact solution.

**Learners.**
- *Exact learner* (one weight per angular mode and radius): for each radius r_i, the least-squares fit of the
  targets at r_i on the features a_0 and a_k cos kθ_j + b_k sin kθ_j, k = 1, …, 8 (one weight w_{k,i} per mode,
  shared by its cosine and sine). It can represent the exact solution (w_{k,i} = r_i^k), and with unlimited budget
  its weights converge to the mean targets T_k(r_i) of C3.
- *FNO*: `neuralop.models.FNO` on the 16 × 64 polar grid, input channels g(θ_j), r_i, cos θ_j, sin θ_j, trained with
  Adam on the squared error to the targets (dropped points masked).

**Target types at equal budget** (each step of every walk counts towards B):
(a) `a_wosno`; (b) `b_fine`; (c) walks cut after m = 1 or 4 steps and closed with the current operator's value
at the walk's position; (d) target (c) plus a randomly truncated, reweighted continuation (Rhee and Glynn 2015),
unbiased for the uncapped walk; plus the coarse shells `shell_1e-2`, `shell_2e-2`.

**Bias floor of an arm.** The relative L2 error of the mean-target operator (a_0 T_0 + Σ T_k(·) …) against u, averaged
over the test instances: the error an operator trained on that arm's targets cannot go below, however large the
budget, if it learns the mean target.

## 5. What verify.py must do

Built only from this file, in Python with numpy/scipy/mpmath (exact rational or interval arithmetic where a claim is
exact): (1) C1 by its own method (independent of the series formula); (2) C3–C4 by its own walk simulator and seeds;
(3) C5 from `results/` files (format documented in the README at that point); (4) print PASS/FAIL per claim and a
final line `ALL PASS` or `FAIL`.

## 6. Result files for C5

- `results/train/<learner>_<arm>_<budget>_s<seed>.json` (budget written like `1e08`) and `results/train_long/…`
  (FNO with 10,000 training steps): keys `learner`, `arm`, `rule` (present in runs from 2 Dec 23:05 on; otherwise
  the arm's name gives the rule, §2), `budget`, `seed`, `steps_used`, `n_instances`,
  `test_rel_l2_mean`, `test_rel_l2_median`, and `weights` ([k][i], exact learner) or `history` (FNO).
- FNO runs: the `.npz` file with the same stem holds `pred`, the test predictions, shape (256, 16, 64) = (instance,
  radius r_i, angle θ_j) (float16 in the published files). Exact-learner runs have no `.npz`: their test predictions
  are û(r_i, θ_j) = w_{0,i} a_0 + Σ_{k=1}^{8} w_{k,i} (a_k cos kθ_j + b_k sin kθ_j) with the saved `weights`.
- Test instances: `rng = numpy.random.default_rng(12345)`; `a = rng.uniform(-1, 1, size=(256, 9))`; then
  `b = rng.uniform(-1, 1, size=(256, 9))`; `b[:, 0] = 0` (a_0 … a_8 and b_0 … b_8 in that order).
- Check: recompute each `test_rel_l2_mean` from `pred` and the exact solution (§2); for the exact learner, compare
  the fitted weights at budget 10⁸ with the predicted mean targets T_k(r_i) of the same rule (for `c4`, `c25`, `d25`
  the rule is `shell_1e-3`), allowing for the noise shown by the spread across seeds.

## 7. The two-shell correction (added 3 Dec 2026)

**Definition.** A plain walk (s = 1, no cap) with shell ε is run as in §2 until it stops (first n with d_n ≤ ε,
angle θ_1 = arg x_τ). Along the same walk, θ_2 is the angle at the first n ≥ 0 with d_n ≤ 2ε (possibly n = 0 if the
start is already within 2ε; this visit comes at or before the stop, so it costs no extra steps). The corrected
output for data g is Z = 2 g(θ_1) − g(θ_2). Arms: `two_1e-2` (ε = 0.01) and `two_2e-2` (ε = 0.02). Steps are
counted as for the plain ε walk.

**Claims.**
C6a. Because the walk up to its first visit within 2ε is exactly a plain walk with shell 2ε, the mean corrected
target for data cos kθ at (r, 0) is 2·T_k^{(ε)}(r) − T_k^{(2ε)}(r), with T^{(ε)} the plain-shell mean targets of §3
(rules `shell_1e-2`, `shell_2e-2`, `shell_4e-2` = plain 4e−2). Stored in `results/predictions.json` under
`two_shell[<arm>]["mean_output"][k][i]`; measured in `results/measured_<arm>.json` (same keys as §3, with the walk
outputs 2cos kθ_1 − cos kθ_2). Check by an independent simulation of the two-shell walk.
C6b. Predicted bias floors (relative L2, as in §4): `two_1e-2` 0.109% (against 1.138% for the plain 0.01 shell);
`two_2e-2` 5.35% (against 2.29% for the plain 0.02 shell): at ε = 0.02 the outermost grid radius (start distance
0.031) is inside the 2ε shell, so θ_2 is the start angle and the correction overshoots there.
C6c. Training runs for these arms (both learners, budgets 1e6–1e8, seeds 0–2) follow §6's file format; recompute
their errors as in C5, and check the exact learner's 1e8 weights against C6a's means.
