"""
Group ENAR for CRP-D-R.
<2006> <heuristic> <restricted> <single-bay> <CRP-D-R>
Equation (2) uses the number of blocks in each group. Blocks already in the
stack being scored are excluded from those counts.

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

from functools import lru_cache
from typing import Optional


def choose_destination(stacks, source, max_tiers) -> Optional[int]:
    """Destination of the top of ``source`` with the smallest ENAR increase."""
    if not stacks[source]:
        return None
    blocker = stacks[source][-1]
    bay = _counts(stacks)
    best = None
    for index, stack in enumerate(stacks):
        if index == source or len(stack) >= max_tiers:
            continue
        earliest = min(stack) if stack else None
        before = _stack_enar(stack, bay, stacks, max_tiers)
        after = _stack_enar(stack + [blocker], bay, stacks, max_tiers)
        confirmed = int(earliest is not None and blocker > earliest)
        score = after - before + confirmed
        if best is None or score < best[0] or (score == best[0] and index < best[1]):
            best = (score, index)
    return None if best is None else best[1]


def bay_enar(stacks, max_tiers) -> float:
    """Sum of Equation (2) over the stacks."""
    bay = _counts(stacks)
    return sum(_stack_enar(stack, bay, stacks, max_tiers) for stack in stacks)


def _counts(stacks):
    found = {}
    for stack in stacks:
        for group in stack:
            found[group] = found.get(group, 0) + 1
    return tuple(sorted(found.items()))


def _stack_enar(stack, bay, stacks, max_tiers) -> float:
    height = len(stack)
    if height >= max_tiers:
        return 0.0
    total = sum(count for _, count in bay)
    stack_count = len(stacks)
    if height * stack_count > total:
        limit = height + 1
    else:
        limit = (total + stack_count - 1) // stack_count
    limit = min(limit, max_tiers)
    empty_slots = max(0, limit - height)
    if empty_slots == 0 or total == 0:
        return 0.0
    excluded = {}
    for group in stack:
        excluded[group] = excluded.get(group, 0) + 1
    spec = tuple((group, count, excluded.get(group, 0)) for group, count in bay)
    earliest = min(stack) if stack else bay[-1][0] + 1
    return _expected(empty_slots, earliest, limit, total, spec)


@lru_cache(maxsize=None)
def _expected(slots, earliest, limit, total, spec) -> float:
    """Equation (2). ``spec`` is ``(group, bay count, count inside this stack)``."""
    if slots <= 0:
        return 0.0
    outside = total - limit + slots
    if outside <= 0:
        return 0.0
    good = 0.0
    covered = 0
    for group, bay, inside in spec:
        if group > earliest:
            break
        remaining = bay - inside
        if remaining <= 0:
            continue
        covered += remaining
        good += remaining * _expected(slots - 1, group, limit, total, spec)
    later = outside - covered
    if later < 0:
        later = 0
    bad = later * (1.0 + _expected(slots - 1, earliest, limit, total, spec))
    return (good + bad) / outside
