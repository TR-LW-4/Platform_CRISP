"""
Greedy solution used as the first incumbent of CMTSDU.

------------------------------- Reference --------------------------------
F. Forster, A. Bortfeldt,
"A tree search procedure for the container relocation problem",
Computers & Operations Research 39 (2012) 299–309.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from algorithms.duplicate.CRP_D_U.utility.operator import fb


def greedy(stacks, max_tiers):
    """Moves ``[(source, destination), ...]``; a missing destination is a retrieval."""
    state = [list(stack) for stack in stacks]
    moves = []
    while any(state):
        lowest = min(priority for stack in state for priority in stack)
        removes = [source for source, stack in enumerate(state) if stack and stack[-1] == lowest]
        if removes:
            state[removes[0]].pop()
            moves.append((removes[0], None))
            continue
        chosen = fb.choose_move(state, max_tiers)
        if chosen is None:
            raise ValueError(f"greedy cannot retrieve container {lowest}")
        source, destination = chosen
        state[destination].append(state[source].pop())
        moves.append(chosen)
    return moves
