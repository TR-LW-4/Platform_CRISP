"""
Rollout of one relocation rule for CRP-R
<heuristic> <restricted> <single-bay> <CRP-R>
operator --- min_max --- Relocation rule from the operator folder --- min_max, sdh, pr1, pr2, pr4, chain, chain_f, enar, difference1, lookahead, gah, blocking_index, vrh

------------------------------- Reference --------------------------------
Cite the paper listed in the Reference section of the chosen operator.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

import importlib

from algorithms.ALGORITHM import Algorithm


class Rollout(Algorithm):

    def main(self):
        name = self.parameter("operator", "min_max", str)
        module = importlib.import_module("algorithms.distinct.CRP_R.utility.operator." + name)
        choose = module.choose_destination
        state = [list(stack) for stack in self.problem.stacks]
        height = self.problem.max_tiers
        relocations = []

        while True:
            present = [priority for stack in state for priority in stack]
            if not present:
                return self.problem.replay(relocations)
            target = min(present)
            source = next(index for index, stack in enumerate(state) if target in stack)

            if state[source][-1] == target:
                state[source].pop()
                continue

            destination = choose(state, height)
            relocations.append((source, destination))
            container = state[source].pop()
            state[destination].append(container)