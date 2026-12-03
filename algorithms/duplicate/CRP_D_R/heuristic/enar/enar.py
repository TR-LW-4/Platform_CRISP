"""
Group ENAR heuristic for CRP-D-R
<2006> <heuristic> <restricted> <single-bay> <CRP-D-R>

------------------------------- Reference --------------------------------
K.H. Kim, G.P. Hong,
"A heuristic rule for relocating blocks",
Computers & Operations Research 33 (2006) 940–954. Sections 3.2 and 3.3.2.
Each stack contributes its uppermost block of the current group. Blocks
above that block are relocated from the top down, and the plan with the
smallest R[a] is carried out.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.ALGORITHM import Algorithm

from .relocations import relocations


class ENAR(Algorithm):

    def main(self):
        moves = relocations(self.problem.stacks, self.problem.max_tiers)
        return self.problem.replay(moves)
