"""
Echelon large-neighborhood search for restricted stowage relocation.
<2026> <metaheuristic> <restricted> <single-bay> <CRP-Stow-R>
iterations --- 10 --- Randomized constructions; the best one is kept
neighbors --- 10 --- Neighborhood searches applied to each construction
no_improve --- 3 --- Consecutive non-improving neighbors before a search stops
seed --- 0 --- Seed for tie breaks and worse-solution acceptance
moved --- 2 --- A container relocated more times than this is a poor relocation
block --- 3 --- More blockers than this make the target's last relocation poor
target_moves --- 3 --- More relocations than this make the retrieval a poor target
init_fit --- 1 --- Initial weight of every poor-move type
alpha --- 1.1 --- Weight increase after a move type improves the solution
beta --- 0.95 --- Cooling factor after a non-improving neighbor
temperature --- 1 --- Initial temperature of the Metropolis test
boltzmann --- 1 --- Scale of the Metropolis test

------------------------------- Reference --------------------------------
N. Wang, X. Ma, R. Yang, J. Hu,
"Optimization of partially ordered container relocation problem with
rolled containers",
Computers & Operations Research 191 (2026) 107434.
The search is the paper's GRASP without rolled containers: randomized
echelon construction, then correction of poor relocations and poor targets.
Deadlock is used only when a drop-off stack is chosen. The paper states the
iteration counts and illustrates the poor-move thresholds; it does not state
the Metropolis constants.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

import random

from algorithms.ALGORITHM import Algorithm
from .search import relocations


class ELNS(Algorithm):
    compatible_problems = ["CRP-Stow-R"]

    def main(self):
        rng = random.Random(self.parameter("seed", 0, int))
        moves = relocations(
            self.problem.stacks,
            self.problem.max_tiers,
            iterations=self.parameter("iterations", 10, int),
            neighbors=self.parameter("neighbors", 10, int),
            no_improve=self.parameter("no_improve", 3, int),
            moved=self.parameter("moved", 2, int),
            block=self.parameter("block", 3, int),
            target_moves=self.parameter("target_moves", 3, int),
            init_fit=self.parameter("init_fit", 1.0, float),
            alpha=self.parameter("alpha", 1.1, float),
            beta=self.parameter("beta", 0.95, float),
            temperature=self.parameter("temperature", 1.0, float),
            boltzmann=self.parameter("boltzmann", 1.0, float),
            rng=rng,
        )
        return self.problem.replay(moves)
