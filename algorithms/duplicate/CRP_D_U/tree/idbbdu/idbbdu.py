"""
Iterative deepening branch and bound for CRP-D-U
<2023> <exact> <unrestricted> <single-bay> <CRP-D-U>
time_limit --- 0 --- Time limit (s); 0 runs until optimality is proven

------------------------------- Reference --------------------------------
B. Jin, S. Tanaka,
"An exact algorithm for the unrestricted container relocation problem with
 new lower bounds and dominance rules",
European Journal of Operational Research 304 (2023) 494–514.
Stack entries are group numbers. A repeated number is one group, and every
top of the current group is retrieved. The search, LB1, LB-TS, and the JZW
and SM-2 probes live under CRP_D_U/utility.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm

from .search import IDBBSearch


class IDBBDU(Algorithm):

    def main(self):
        time_limit = self.parameter("time_limit", 0.0, float)
        search = IDBBSearch(self.problem.stacks, self.problem.max_tiers, time_limit)
        relocations = search.run()
        if relocations is None:
            raise ValueError("IDBBDU found no feasible solution")
        return self.problem.replay([(s, d) for _, s, d in relocations])
