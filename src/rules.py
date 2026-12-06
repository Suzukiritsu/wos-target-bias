"""Walk-on-spheres stopping rules used in this probe (unit disk, Laplace's equation).

A rule says, for the walk's step number j = 0, 1, 2, ... (steps already taken), how large the next sphere is as a
fraction of the distance d to the boundary, when the walk stops, and what happens to walks that have not stopped
after `cap` steps.

  eps        stop as soon as the distance to the boundary is <= eps, and return g at the nearest boundary point
  shrink     sphere radius = shrink * d for steps j < n_shrink, then d (maximal spheres)
  cap        None, or the largest number of steps; a walk not in the shell after `cap` steps is cut
  cut        'drop' (the walk is left out of the average, as zombie's walk_on_stars.h does) or
             'zero' (it scores 0, as zombie_Laplace's walk_on_spheres.h does without a callback)

WOSNO_2D copies the rule WoS-NO's 2D training executes: configs/solver/wos2d.yaml (epsilonShell 0.001,
maxWalkLength 25, setpsBeforeUsingMaximalSpheres 10) run through zombie's walk_on_stars.h. WoS-NO's binding
(bindings/zombie/demo/demo.cpp, runWalkOnStars_sampled) requests SolutionAndGradient, so walks go through
estimateSolutionAndGradient: the first step, of radius 0.99 * distance, is taken outside walk() and does not count
towards walkLength; inside walk() the radius is 0.99 * distance while walkLength < 10 and maximal afterwards, and a
walk is abandoned when walkLength exceeds 25. So 11 steps are shrunk, positions x_1..x_26 are tested against the
shell, and a cut walk is left out of the average after sampling a 27th step. (The 10^-3 floor on the shrunk radius,
max(0.99 d, 0.001), is ignored: it differs from 0.99 d only for 0.001 < d < 0.00101.)
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Rule:
    eps: float
    shrink: float = 1.0
    n_shrink: int = 0
    cap: Optional[int] = None
    cut: str = "drop"
    name: str = ""

    def radius_factor(self, j: int) -> float:
        return self.shrink if j < self.n_shrink else 1.0


WOSNO_2D = Rule(eps=1e-3, shrink=0.99, n_shrink=11, cap=26, cut="drop", name="WoS-NO 2D (drop)")
# the same stepping, with cut walks scored 0 as zombie_Laplace's walk_on_spheres.h does without a callback
WOSNO_2D_ZERO = Rule(eps=1e-3, shrink=0.99, n_shrink=11, cap=26, cut="zero", name="WoS-NO 2D stepping, cut walks scored 0")


def plain(eps: float, cap: Optional[int] = None, cut: str = "drop") -> Rule:
    return Rule(eps=eps, cap=cap, cut=cut, name=f"plain eps={eps:g}" + (f" cap={cap} {cut}" if cap else ""))
