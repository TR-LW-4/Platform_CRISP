"""
Greedy heuristic for the block relocation problem with a stowage plan.
<2019> <heuristic> <restricted> <single-bay> <CRP-Stow-R>

------------------------------- Reference --------------------------------
S. Tanaka, S. Voß,
"An exact algorithm for the block relocation problem with a stowage plan",
European Journal of Operational Research 279 (2019) 767–781. Section 6.3.
The constructed sequence only relocates containers above the chosen target,
so it is feasible for the restricted problem and a feasible upper bound for
the unrestricted problem.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm
from .greedy import relocations


class TV(Algorithm):
    compatible_problems = ["CRP-Stow-R"]

    def main(self):
        moves = relocations(
            self.problem.stacks,
            self.problem.max_tiers,
            self.problem.vessel_heights,
        )
        return self.problem.replay(moves)
