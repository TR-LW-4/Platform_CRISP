from problems.MOVE import Move
from problems.PROBLEM import BaseProblem


def freeze(stacks):
    return tuple(tuple(stack) for stack in stacks)


def loaded_from(stacks, heights):
    """Next open tier of every vessel stack."""
    nxt = list(heights)
    for stack in stacks:
        for vessel_stack, vessel_tier in stack:
            if vessel_tier < nxt[vessel_stack]:
                nxt[vessel_stack] = vessel_tier
    return nxt


def normalize(stacks, heights):
    """Retrieve every container that is already on top of its vessel slot.

    The number of yard stacks is preserved, including stacks that become empty.
    """
    state = [list(stack) for stack in stacks]
    progressed = True
    while progressed:
        progressed = False
        loaded = loaded_from(state, heights)
        for stack in state:
            if not stack:
                continue
            vessel_stack, vessel_tier = stack[-1]
            if vessel_tier != loaded[vessel_stack]:
                continue
            stack.pop()
            progressed = True
            break
    return state


def top_target(stack, loaded):
    """Index of the highest container whose vessel slot is already open."""
    for index in range(len(stack) - 1, -1, -1):
        vessel_stack, vessel_tier = stack[index]
        if vessel_tier == loaded[vessel_stack]:
            return index
    return None


def replay(problem, relocations):
    state = [list(stack) for stack in problem.stacks]
    loaded = [0] * len(problem.vessel_heights)
    moves = []

    def retrieve():
        progressed = True
        while progressed:
            progressed = False
            for index, stack in enumerate(state):
                if not stack:
                    continue
                vessel_stack, vessel_tier = stack[-1]
                if vessel_tier != loaded[vessel_stack]:
                    continue
                container = stack.pop()
                loaded[vessel_stack] += 1
                moves.append(Move(container, (index, len(stack) + 1), None))
                progressed = True
                break

    retrieve()
    height = problem.max_tiers
    for source, destination in relocations:
        if source == destination or not state[source] or len(state[destination]) >= height:
            raise ValueError(f"illegal relocation {(source, destination)}")
        container = state[source].pop()
        state[destination].append(container)
        moves.append(Move(
            container,
            (source, len(state[source]) + 1),
            (destination, len(state[destination])),
        ))
        retrieve()
    if any(state):
        raise ValueError("relocations do not empty the bay")
    return moves


class CRP_Stow_R(BaseProblem):
    name = "CRP-Stow-R"
    rule = "R"
    order = "stowage"

    def replay(self, relocations):
        return replay(self, relocations)


class CRP_Stow_U(BaseProblem):
    name = "CRP-Stow-U"
    rule = "U"
    order = "stowage"

    def replay(self, relocations):
        return replay(self, relocations)