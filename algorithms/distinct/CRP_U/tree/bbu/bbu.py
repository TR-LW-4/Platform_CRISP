"""
Branch and bound for CRP-U
<2018> <exact> <unrestricted> <single-bay> <CRP-U>
lb --- 4 --- Lower bound from the LB folder: 1 (LB1), 2 (LB2), or 4 (LB-N, as in the paper)
time_limit --- 0 --- Time limit (s); 0 runs until optimality is proven

------------------------------- Reference --------------------------------
S. Tanaka, F. Mizuno,
"An exact algorithm for the unrestricted block relocation problem",
Computers & Operations Research 95 (2018) 12–31.
The upper bound is the TM rule of the same paper (utility/operator/tm.py).
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm

from .search import BBSearch


class BBU(Algorithm):

    def main(self):
        lb = self.parameter("lb", 4, int)
        time_limit = self.parameter("time_limit", 0.0, float)
        search = BBSearch(self.problem.stacks, self.problem.max_tiers, lb, time_limit)
        relocations = search.run()
        return self.problem.replay([(s, d) for s, d, _ in relocations])
