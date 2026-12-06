# Short proofs

Notation as in the README: walk on spheres with maximal spheres, stopping shell of width ε, stopping depth δ, exit
point x*, boundary data g, harmonic extension u.

## Result 1: the shell moves the boundary inward

Assume that, as ε → 0, the stopping depth becomes independent of the exit point: E[δ f(x*)] = c ε Hf(x) + o(ε) for
continuous f on the boundary, where Hf is the harmonic function with boundary values f. Since u is harmonic and
bounded, optional stopping gives E[u(x_τ)] = u(x). Near the boundary, x* − x_τ = δ ν(x*) with ν the outward normal, so
Taylor's theorem gives u(x*) = u(x_τ) + δ ∂_ν u(x*) + O(δ²). Taking means,

  E[g(x*)] = u(x) + E[δ ∂_ν u(x*)] + O(ε²) = u(x) + c ε H(∂_ν u)(x) + o(ε).

In the unit disk with g = cos kθ, u = r^k cos kθ and ∂_ν u = k cos kθ on the circle, so H(∂_ν u) = k u and the mean
target is (1 + ckε) u + o(ε). This equals, to first order, the solution on the disk of radius 1 − cε, which is
(r/(1 − cε))^k cos kθ.

## Result 1: c = 1/2 in 3D

Near a flat boundary the height of a walk at height h moves to the height of a uniform point on the sphere of radius h
around it, which is uniform on [0, 2h] (Archimedes). Given that a step from height h ≥ ε ends below ε, the new height is
therefore uniform on [0, ε), whatever h is. So the stopping depth is uniform on [0, ε) and its mean is exactly ε/2.

## Result 1: 1/3 ≤ c ≤ 1 − 2/π in 2D

In 2D the height moves from h to h(1 + sin φ), φ uniform. For t ≥ 1 let m(t) = E[t(1 + sin φ) | t(1 + sin φ) < 1]. Put
ψ = φ − 3π/2, so 1 + sin φ = 1 − cos ψ with ψ uniform on (−π, π]; the step stops the walk exactly when |ψ| < θ, where
1 − cos θ = 1/t and θ ∈ (0, π/2]. Then

  m(t) = t · (1/θ) ∫₀^θ (1 − cos ψ) dψ = (θ − sin θ) / (θ (1 − cos θ)).

At t = 1, θ = π/2 and m = 1 − 2/π. Writing ψ = sθ with s uniform on [0, 1], m = E[(sin(sθ/2)/sin(θ/2))²]; since
x cot x decreases on (0, π/2), each ratio sin(sθ/2)/sin(θ/2) increases with θ, so m increases with θ, that is, decreases
with t; as θ → 0 the ratio tends to s and m → E[s²] = 1/3. Conditioning on the height before the last step,
E[h_τ] = ε E[m(h_{τ−1}/ε)], a weighted average of values of m over t ≥ 1 with positive weight on t > 1, so the mean
stopping depth lies strictly between ε/3 and (1 − 2/π)ε for every start, and its limit c for a start far away lies in
[1/3, 1 − 2/π].

## Result 1: the exact 2D constant (Spitzer's identity, earlier work)

Take logs: S_n = log h_n is a random walk whose steps log(1 + sin φ) have mean −log 2, stopped the first time it falls
below log ε. The stopping depth divided by ε is e^(−O), where O ≥ 0 is the overshoot below log ε. For a start far from
the boundary the overshoot has the renewal-theory limit law, under which E[e^(−O)] = (1 − E e^(−H))/E[H], with H a
descending ladder height. Spitzer's identity gives 1 − E e^(−H) = exp(−Σ_n E[e^(S_n); S_n < 0]/n) and, with Wald's
identity, E[H] = log 2 · exp(Σ_n P(S_n ≥ 0)/n) (starting from S_0 = 0). Dividing,
c = exp(−Σ_n E[min(e^(S_n), 1)]/n)/log 2 = exp(−Σ_n E[min(P_n, 1)]/n)/log 2 = 0.339932832 (src/constant_c.py).

## Result 2: the one-dimensional recursion

From z_n = r e^{iθ} the walk moves to z_n + (1 − r) e^{iφ}; with ψ = φ − θ (uniform, independent of the past),
z_{n+1} = e^{iθ}(r + (1 − r) e^{iψ}). So |z_{n+1}| = ρ(r, ψ) = |r + (1 − r)e^{iψ}| and the angle turned,
α(r, ψ) = arg(r + (1 − r)e^{iψ}), depend only on r and ψ. Let F_k(r) = E[e^{ik(arg z_τ − arg z₀)}] for a start at
radius r. By rotation invariance the mean target for data cos kθ started at r e^{iθ} is Re(e^{ikθ} F_k(r)); F_k is real
by reflection symmetry; F_k = 1 in the shell; and conditioning on the first step,

  F_k(r) = (1/2π) ∫₀^{2π} e^{ik α(r,ψ)} F_k(ρ(r, ψ)) dψ.

With a step cap N, F_k^{(n)}(r) = E[e^{ik(arg z_τ − arg z₀)}; τ ≤ n] satisfies the same equation with F_k^{(n−1)} on the
right, F_k^{(0)} = 1 in the shell and 0 outside, and the mean over kept walks is Re(e^{ikθ} F_k^{(N)}(r)) / F_0^{(N)}(r).

## Result 3: when leaving out cut walks inflates a mode

Score kept walks by u(z_τ) with u = Re z^k (this differs from the output by at most kε). Optional stopping at
min(τ, N) gives u(z₀) = E[u(z_τ); τ ≤ N] + E[u(z_N); τ > N]. With q = P(τ > N) and
κ = E[u(z_N) | τ > N]/u(z₀),

  E[u(z_τ) | τ ≤ N] = u(z₀) (1 − qκ)/(1 − q),

which exceeds u(z₀) exactly when κ < 1. For k = 0, κ = 1 and nothing changes.
