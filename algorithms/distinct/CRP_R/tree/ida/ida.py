"""
Iterative deepening A* for CRP-R
<2012> <tree> <restricted> <single-bay> <CRP-R>
lb_mode --- lb3 --- Lower bound: lb1, lb2, or lb3
probe_mode --- pr4 --- Probe heuristic: pr1, pr2, pr3, or pr4

------------------------------- Reference --------------------------------
W. Zhu, H. Qin, A. Lim, H. Zhang,
"Iterative deepening A* algorithms for the container relocation problem",
IEEE Transactions on Automation Science and Engineering 9 (2012) 710–722.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from __future__ import annotations

from algorithms.ALGORITHM import Algorithm

from .search import search


class IDA(Algorithm):

    def main(self):
        raw, _cost = search(
            self.problem.stacks,
            self.problem.max_tiers,
            lb_mode=self.parameter("lb_mode", "lb3", str),
            probe_mode=self.parameter("probe_mode", "pr4", str),
        )
        return self.problem.replay(
            (source, destination) for _, source, destination in raw if destination is not None
        )