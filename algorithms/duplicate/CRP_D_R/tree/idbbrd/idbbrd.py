"""
Iterative deepening branch-and-bound for CRP-D-R
<2016> <exact> <restricted> <single-bay> <CRP-D-R>
time_limit --- 0 --- Time limit (s); 0 runs until optimality is proven

------------------------------- Reference --------------------------------
S. Tanaka, K. Takii,
"A faster branch-and-bound algorithm for the block relocation problem",
IEEE Transactions on Automation Science and Engineering 13 (2016) 181–190.
Stack entries are group numbers. A repeated number is one group, and every
top of the current group is retrieved. Only containers above a chosen
current-group target may be relocated. The lower bound is LB4e and the
upper bound is the greedy rule in the same paper.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm

from .search import run


class IDBBRD(Algorithm):

    def main(self):
        time_limit = self.parameter("time_limit", 0.0, float)
        return self.problem.replay(run(self.problem.stacks, self.problem.max_tiers, time_limit))
