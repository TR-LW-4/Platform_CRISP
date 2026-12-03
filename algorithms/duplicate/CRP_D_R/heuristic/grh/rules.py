"""
Source and destination rules for the group relocation heuristic.

------------------------------- Reference --------------------------------
Q. Zeng, Y. Feng, Z. Yang,
"Integrated optimization of pickup sequence and container rehandling
 based on partial truck arrival information",
Computers & Industrial Engineering 127 (2019) 366–382.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""


def h1(stacks, max_tiers):
    """H6 destination order, one blocker at a time."""
    return _run(stacks, max_tiers, _choose_h6)


def h2(stacks, max_tiers):
    """H6 order, with relocation interruptions as the last resort."""
    return _run(stacks, max_tiers, _choose_ah1)


def h3(stacks, max_tiers):
    """H6 order, with the blocking index as the last resort."""
    return _run(stacks, max_tiers, _choose_ah2)


def h4(stacks, max_tiers):
    """Assign every blocker above the target by adjusted RI, then move top down."""
    return _run(stacks, max_tiers, _choose_ah1, planned=True)


def h5(stacks, max_tiers):
    """Assign every blocker above the target by adjusted BI, then move top down."""
    return _run(stacks, max_tiers, _choose_ah2, planned=True)


def _run(stacks, max_tiers, choose, planned=False):
    """Relocations ``[(source, destination), ...]``.

    A top of the current group is retrieved, lowest stack index first, and
    again after every relocation. The destination rule uses the group of the
    container being moved. Within one group, left to right and bottom to top
    is the truck order; it only breaks a tie between stacks.
    """
    state = _annotate(stacks)
    moves = []
    limit = sum(len(stack) for stack in state) * max(max_tiers, 1) + 5
    plan = []
    plan_source = None
    while any(state):
        if len(moves) > limit:
            raise ValueError("GRH did not empty the yard")
        _retrieve(state)
        if not any(state):
            break
        group = min(item for stack in state for item, _ in stack)
        source = _select_source(state, group)
        if source is None:
            raise ValueError("GRH found no stack for the current group")
        blocker = state[source][-1][0]
        if planned:
            if plan_source != source or not plan:
                plan = _precompute(state, source, group, max_tiers, choose)
                plan_source = source
            destination = plan.pop(0) if plan else None
            if not _fits(state, source, destination, max_tiers):
                destination = choose(state, source, blocker, max_tiers, None, {})
                plan = []
        else:
            destination = choose(state, source, blocker, max_tiers, None, {})
        if not _fits(state, source, destination, max_tiers):
            raise ValueError("GRH found no destination")
        state[destination].append(state[source].pop())
        moves.append((source, destination))
    return moves


def _annotate(stacks):
    """``(group, rank)`` with rank 1 the earliest container of that group."""
    counts = {}
    state = []
    for stack in stacks:
        ranked = []
        for group in stack:
            counts[group] = counts.get(group, 0) + 1
            ranked.append((group, counts[group]))
        state.append(ranked)
    return state


def _select_source(state, group):
    """Buried target whose other containers leave latest; earliest truck wins a tie."""
    best = None
    for index, stack in enumerate(state):
        if not stack or stack[-1][0] == group:
            continue
        ranks = [rank for item, rank in stack if item == group]
        others = [item for item, _ in stack if item != group]
        if not ranks or not others:
            continue
        key = (-min(others), min(ranks), index)
        if best is None or key < best[0]:
            best = (key, index)
    return None if best is None else best[1]


def _choose_h6(state, source, group, max_tiers, depth, extra):
    """Smallest later group, then empty, then the same group, else closest group and BI."""
    first, empty, same, earlier = _tiers(state, source, group, max_tiers)

    def score(index):
        stack = state[index]
        earliest = min(item for item, _ in stack)
        blocking = _bi(stack) + _below(extra.get(index, ()), depth)
        return (-earliest, blocking, index)

    return _finish(first, empty, same, earlier, score)


def _choose_ah1(state, source, group, max_tiers, depth, extra):
    """H6 order, with the fewest earlier containers as the last resort."""
    first, empty, same, earlier = _tiers(state, source, group, max_tiers)

    def score(index):
        stack = state[index]
        earliest = min(item for item, _ in stack)
        interruptions = _ri(stack, group) + _below(extra.get(index, ()), depth)
        return (interruptions, -earliest, index)

    return _finish(first, empty, same, earlier, score)


def _choose_ah2(state, source, group, max_tiers, depth, extra):
    """H6 order, with the smallest blocking index as the last resort."""
    first, empty, same, earlier = _tiers(state, source, group, max_tiers)

    def score(index):
        stack = state[index]
        earliest = min(item for item, _ in stack)
        blocking = _bi(stack) + _below(extra.get(index, ()), depth)
        return (blocking, -earliest, index)

    return _finish(first, empty, same, earlier, score)


def _precompute(state, source, group, max_tiers, choose):
    """Destinations of the blockers above ``group``, applied top down."""
    blockers = []
    for depth, (item, _) in enumerate(reversed(state[source])):
        if item == group:
            break
        blockers.append((depth, item))
    extra = {}
    chosen = {}
    for depth, blocker in sorted(blockers, key=lambda item: (-item[1], item[0])):
        destination = choose(state, source, blocker, max_tiers, depth, extra)
        if destination is None:
            continue
        extra.setdefault(destination, []).append((blocker, depth))
        chosen[depth] = destination
    return [chosen[depth] for depth, _ in blockers if depth in chosen]


def _tiers(state, source, group, max_tiers):
    first, empty, same, earlier = [], [], [], []
    for index, stack in _candidates(state, source, max_tiers):
        if not stack:
            empty.append(index)
            continue
        earliest = min(item for item, _ in stack)
        if earliest > group:
            first.append((earliest, index))
        elif earliest == group:
            same.append(index)
        else:
            earlier.append(index)
    return first, empty, same, earlier


def _finish(first, empty, same, earlier, score):
    if first:
        return min(first)[1]
    if empty:
        return min(empty)
    if same:
        return min(same)
    if earlier:
        return min(earlier, key=score)
    return None


def _candidates(state, source, max_tiers):
    for index, stack in enumerate(state):
        if index != source and len(stack) < max_tiers:
            yield index, stack


def _ri(stack, group):
    """Containers already in ``stack`` that leave before ``group``."""
    return sum(item < group for item, _ in stack)


def _bi(stack):
    """Containers above the earliest group after one more container is added."""
    if not stack:
        return 0
    earliest = min(item for item, _ in stack)
    index = max(position for position, (item, _) in enumerate(stack) if item == earliest)
    return len(stack) - index


def _below(placed, depth):
    """Already assigned containers that were lower, so this one is placed beneath them."""
    if depth is None:
        return 0
    return sum(depth < assigned for _, assigned in placed)


def _fits(state, source, destination, max_tiers):
    return (destination is not None and destination != source
            and 0 <= destination < len(state) and len(state[destination]) < max_tiers)


def _retrieve(state):
    progressed = True
    while progressed and any(state):
        progressed = False
        group = min(item for stack in state for item, _ in stack)
        for stack in state:
            if stack and stack[-1][0] == group:
                stack.pop()
                progressed = True
                break
