"""
Restricted relocation sequence for the group ENAR heuristic.

------------------------------- Reference --------------------------------
K.H. Kim, G.P. Hong,
"A heuristic rule for relocating blocks",
Computers & Operations Research 33 (2006) 940–954. Sections 3.2 and 3.3.2.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.duplicate.CRP_D_R.utility.operator.enar import bay_enar, choose_destination


def relocations(stacks, max_tiers):
    """Restricted relocations ``[(source, destination), ...]``."""
    state = [list(stack) for stack in stacks]
    moves = []
    limit = sum(len(stack) for stack in state) * max(max_tiers, 1) + 5
    while any(state):
        if len(moves) > limit:
            raise ValueError("ENAR did not empty the yard")
        _retrieve(state)
        if not any(state):
            break
        group = min(item for stack in state if stack for item in stack)
        best = None
        for source, stack in enumerate(state):
            if group not in stack or stack[-1] == group:
                continue
            planned = _plan(state, source, group, max_tiers)
            if planned is None:
                continue
            score, plan = planned
            if best is None or score < best[0] or (score == best[0] and source < best[1]):
                best = (score, source, plan)
        if best is None:
            raise ValueError("ENAR found no stack for the current group")
        for source, destination in best[2]:
            state[destination].append(state[source].pop())
            moves.append((source, destination))
    return moves


def _plan(state, source, group, max_tiers):
    """Relocate every block above the uppermost ``group`` in ``source``."""
    trial = [list(stack) for stack in state]
    before = bay_enar(trial, max_tiers)
    plan = []
    confirmed = 0
    while trial[source][-1] != group:
        destination = choose_destination(trial, source, max_tiers)
        if destination is None:
            return None
        blocker = trial[source][-1]
        landing = trial[destination]
        if landing and blocker > min(landing):
            confirmed += 1
        landing.append(trial[source].pop())
        plan.append((source, destination))
    score = bay_enar(trial, max_tiers) - before + len(plan) + confirmed
    return score, plan


def _retrieve(state):
    progressed = True
    while progressed and any(state):
        progressed = False
        group = min(item for stack in state if stack for item in stack)
        for stack in state:
            if stack and stack[-1] == group:
                stack.pop()
                progressed = True
                break
