"""
TM relocation rule for CRP-U

------------------------------- Reference --------------------------------
S. Tanaka, F. Mizuno,
"An exact algorithm for the unrestricted block relocation problem",
Computers & Operations Research 95 (2018) 12–31.
The upper-bound heuristic of the paper (the PU2 variant of the authors'
code). A blocker goes to the stack with the smallest minimum priority that
keeps it well placed; if none exists, a well-placed top container that can
move without becoming a blocker is moved first so that its stack can
receive the blocker; otherwise the blocker goes to the stack with the
largest minimum priority, or the second largest if that stack has one free
tier left.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

import math
from typing import Optional, Tuple


def choose_move(stacks, max_tiers) -> Optional[Tuple[int, int]]:
    """Return one ``(source, destination)`` relocation of the TM rule."""
    if not any(stacks):
        return None
    lows = [min(stack) if stack else math.inf for stack in stacks]
    target = min(range(len(stacks)), key=lambda s: lows[s])
    blocker = stacks[target][-1]
    if blocker == lows[target]:
        return None
    space = [max_tiers - len(stack) for stack in stacks]
    order = [target] + sorted((s for s in range(len(stacks)) if s != target), key=lambda s: lows[s])

    i = len(order) - 1
    while i > 0 and space[order[i]] == 0:
        i -= 1
    if i == 0:
        return None

    if lows[order[i]] >= blocker:
        i = 1
        while space[order[i]] == 0 or lows[order[i]] < blocker:
            i += 1
        return target, order[i]

    k = 0
    for j in range(i - 1, 0, -1):
        stack = stacks[order[j]]
        if stack and stack[-1] == lows[order[j]] and _below(stack) >= blocker:
            if k == 0 or space[order[j]] < space[order[k]]:
                k = j
    if k > 0:
        d = k + 1
        while space[order[d]] == 0:
            d += 1
        return order[k], order[d]

    if space[order[i]] == 1:
        for j in range(i - 1, 0, -1):
            if space[order[j]] > 0:
                i = j
                break
    return target, order[i]


def _below(stack):
    return min(stack[:-1]) if len(stack) > 1 else math.inf
