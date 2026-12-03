"""Duplicate retrieval order: containers that share a number leave as one group.

A stack holds group numbers, bottom to top. A smaller number leaves sooner.
Every container of the current group may be retrieved once it is on top.
"""

from __future__ import annotations

from problems.MOVE import Move
from problems.PROBLEM import BaseProblem


def targets(remaining):
    if not remaining:
        return ()
    return (min(remaining),)


def replay(problem, relocations):
    """Turn relocations [(source, destination), ...] into the full move sequence.
    A container is retrieved as soon as its group is current and it is on top."""
    state = [list(stack) for stack in problem.stacks]
    moves = []

    def retrieve():
        while True:
            wanted = problem.targets({c for stack in state for c in stack})
            top = next((s for s, stack in enumerate(state) if stack and stack[-1] in wanted), None)
            if top is None:
                return
            moves.append(Move(state[top].pop(), (top, len(state[top]) + 1), None))

    retrieve()
    for source, destination in relocations:
        if source == destination or not state[source] or len(state[destination]) >= problem.max_tiers:
            raise ValueError(f"illegal relocation {(source, destination)}")
        container = state[source].pop()
        state[destination].append(container)
        moves.append(Move(container, (source, len(state[source]) + 1),
                        (destination, len(state[destination]))))
        retrieve()
    if any(state):
        raise ValueError("relocations do not empty the bay")
    return moves


class CRP_D_R(BaseProblem):
    name = "CRP-D-R"
    rule = "R"
    order = "duplicate"

    def targets(self, remaining):
        return targets(remaining)

    def replay(self, relocations):
        return replay(self, relocations)


class CRP_D_U(BaseProblem):
    name = "CRP-D-U"
    rule = "U"
    order = "duplicate"

    def targets(self, remaining):
        return targets(remaining)

    def replay(self, relocations):
        return replay(self, relocations)
