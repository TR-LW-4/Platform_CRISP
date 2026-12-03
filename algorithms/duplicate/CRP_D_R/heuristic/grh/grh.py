"""
Group relocation heuristic for CRP-D-R
<2019> <heuristic> <restricted> <single-bay> <CRP-D-R>
rule --- h1 --- Relocation rule --- h1, h2, h3, h4, h5

------------------------------- Reference --------------------------------
Q. Zeng, Y. Feng, Z. Yang,
"Integrated optimization of pickup sequence and container rehandling
 based on partial truck arrival information",
Computers & Industrial Engineering 127 (2019) 366–382.
The chosen rule relocates containers above the current group.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm

from .rules import h1, h2, h3, h4, h5


_RULES = {"h1": h1, "h2": h2, "h3": h3, "h4": h4, "h5": h5}


class GRH(Algorithm):

    def main(self):
        name = self.parameter("rule", "h1", str)
        rule = _RULES.get(name)
        if rule is None:
            raise ValueError(f"unknown GRH rule {name}")
        moves = rule(self.problem.stacks, self.problem.max_tiers)
        return self.problem.replay(moves)
