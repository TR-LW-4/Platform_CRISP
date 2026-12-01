"""
Rollout of one relocation rule for CRP-U
<heuristic> <unrestricted> <single-bay> <CRP-U>
operator --- dsk --- Relocation rule from the operator folder --- dsk, fb, grec, gren, jzw, lan, sm1, sm2, tm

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


class RolloutU(Algorithm):

    def main(self):
        name = self.parameter("operator", "dsk", str)
        module = importlib.import_module("algorithms.distinct.CRP_U.utility.operator." + name)
        choose = module.choose_move
        state = [list(stack) for stack in self.problem.stacks]
        max_tiers = self.problem.max_tiers
        limit = sum(len(stack) for stack in state) * max_tiers * max(len(state), 1)
        relocations = []
        steps = 0

        while True:
            present = [priority for stack in state for priority in stack]
            if not present:
                return self.problem.replay(relocations)
            target = min(present)
            home = next(index for index, stack in enumerate(state) if target in stack)

            if state[home][-1] == target:
                state[home].pop()
                steps += 1
                continue

            chosen = choose(state, max_tiers)
            if chosen is None or steps > limit:
                raise ValueError(f"operator cannot retrieve container {target}")
            source, destination = chosen
            if source == destination or not state[source] or len(state[destination]) >= max_tiers:
                raise ValueError(f"operator returned an illegal relocation {chosen}")
            relocations.append((source, destination))
            container = state[source].pop()
            state[destination].append(container)
            steps += 1
