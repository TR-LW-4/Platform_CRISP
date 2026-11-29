"""
Virtual relocation heuristic for CRP-R
<2017> <heuristic> <restricted> <single-bay> <CRP-R>

One-shot column assignment. The step-by-step rule used by Rollout lives in
utility/operator/vrh.py and can produce a different sequence.

------------------------------- Reference --------------------------------
C.-J. Ting, K.-C. Wu,
"Optimizing container relocation operations at container yards with
 beam search",
Transportation Research Part E 103 (2017) 17–31.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from __future__ import annotations

from algorithms.ALGORITHM import Algorithm
from algorithms.distinct.CRP_R.utility.operator.vrh import moves


class VRH(Algorithm):

    def main(self):
        plan = moves(self.problem.stacks, self.problem.max_tiers)
        return self.problem.replay(
            (step.source[0], step.destination[0])
            for step in plan
            if step.destination is not None
        )
