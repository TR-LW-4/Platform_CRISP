"""
Randomized echelon construction and poor-move neighborhood search.

------------------------------- Reference --------------------------------
N. Wang, X. Ma, R. Yang, J. Hu,
"Optimization of partially ordered container relocation problem with
rolled containers",
Computers & Operations Research 191 (2026) 107434. Section 5, setting B.
Rolled containers are absent. A due container on top of a yard stack is
retrieved before the next relocation, so the relocation list replays.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from __future__ import annotations

import math


_OFTEN = "often"
_BLOCK = "block"
_INDUCED = "induced"
_REPEAT = "repeat"
_KINDS = (_OFTEN, _BLOCK, _INDUCED, _REPEAT)


def relocations(
    stacks,
    max_tiers,
    iterations=10,
    neighbors=10,
    no_improve=3,
    moved=2,
    block=3,
    target_moves=3,
    init_fit=1.0,
    alpha=1.1,
    beta=0.95,
    temperature=1.0,
    boltzmann=1.0,
    rng=None,
):
    """Return the shortest restricted relocation list found."""
    if rng is None:
        raise ValueError("ELNS requires a random generator")
    initial = [list(stack) for stack in stacks]
    total = sum(len(stack) for stack in initial)
    best = None
    for _ in range(iterations):
        actions = _construct(
            [list(stack) for stack in initial], max_tiers, total, rng, True,
        )
        for _ in range(neighbors):
            candidate = _search(
                actions, initial, max_tiers, total, rng,
                no_improve, moved, block, target_moves,
                init_fit, alpha, beta, temperature, boltzmann,
            )
            if _moves(candidate) < _moves(actions):
                actions = candidate
        if best is None or _moves(actions) < _moves(best):
            best = actions
    return [(action[2], action[3]) for action in (best or ()) if action[0] == "move"]


def _search(
    actions, initial, max_tiers, total, rng,
    no_improve, moved, block, target_moves,
    init_fit, alpha, beta, temperature, boltzmann,
):
    current = actions
    missed = 0
    fitness = {kind: init_fit for kind in _KINDS}
    heat = temperature
    steps = 0
    while missed < no_improve and steps < 200:
        steps += 1
        neighbor, kind = _neighbor(
            current, initial, max_tiers, total, rng, fitness,
            moved, block, target_moves,
        )
        if neighbor is None:
            break
        if _moves(neighbor) < _moves(current):
            current = neighbor
            fitness[kind] *= alpha
            missed = 0
            continue
        if _accept(_moves(neighbor) - _moves(current), heat, boltzmann, rng):
            current = neighbor
        missed += 1
        heat *= beta
    return current


def _accept(increase, heat, boltzmann, rng):
    scale = boltzmann * heat
    if increase <= 0 or scale <= 0:
        return increase <= 0
    return rng.random() < math.exp(-increase / scale)


def _neighbor(
    actions, initial, max_tiers, total, rng, fitness,
    moved, block, target_moves,
):
    flagged = _poor(actions, moved, block, target_moves)
    if not flagged:
        return None, None
    weights = [fitness[kind] for _index, kind in flagged]
    index, kind = rng.choices(flagged, weights=weights, k=1)[0]
    if kind in (_OFTEN, _BLOCK):
        return _repair_move(actions, index, initial, max_tiers, total, rng), kind
    return _repair_target(actions, index, initial, max_tiers, total, rng), kind


def _poor(actions, moved, block, target_moves):
    relocated = {}
    for index, action in enumerate(actions):
        if action[0] == "move":
            relocated.setdefault(action[1], []).append(index)
    flagged = []
    for indexes in relocated.values():
        if len(indexes) > moved:
            flagged.append((indexes[0], _OFTEN))
    for index, action in enumerate(actions):
        if action[0] != "take":
            continue
        container = action[1]
        blockers = [
            earlier for earlier, step in enumerate(actions[:index])
            if step[0] == "move" and step[4] == container
        ]
        if len(blockers) > block:
            earlier = [step for step in relocated.get(container, ()) if step < index]
            if earlier:
                flagged.append((earlier[-1], _BLOCK))
        if len(relocated.get(container, ())) > target_moves:
            flagged.append((index, _REPEAT))
    for index, kind in list(flagged):
        if kind not in (_OFTEN, _BLOCK):
            continue
        target = actions[index][4]
        retrieval = next(
            (
                later for later, step in enumerate(actions)
                if step[0] == "take" and step[1] == target
            ),
            None,
        )
        if retrieval is not None:
            flagged.append((retrieval, _INDUCED))
    return list(dict.fromkeys(flagged))


def _repair_move(actions, index, initial, max_tiers, total, rng):
    prefix = list(actions[:index])
    state = _replay(initial, prefix, max_tiers)
    if index > 0 and actions[index - 1][0] == "move":
        _clear(state, actions[index - 1][4], prefix, max_tiers, total, rng)
    prefix.extend(_construct(state, max_tiers, total, rng, False))
    return prefix


def _repair_target(actions, index, initial, max_tiers, total, rng):
    earlier = [
        position for position in range(index)
        if actions[position][0] == "take"
    ]
    cut = earlier[-1] + 1 if earlier else 0
    prefix = list(actions[:cut])
    state = _replay(initial, prefix, max_tiers)
    prefix.extend(_construct(state, max_tiers, total, rng, False))
    return prefix


def _construct(state, max_tiers, total, rng, deadlock):
    actions = []
    _retrieve(state, actions)
    limit = total * max(max_tiers, 1) * max(len(state), 1) + 5
    steps = 0
    while any(state):
        steps += 1
        if steps > limit:
            raise ValueError("echelon construction did not empty the yard")
        chosen = _target(state, rng)
        if chosen is None:
            break
        source, target = chosen
        while _contains(state, target) and state[source][-1] != target:
            _retrieve(state, actions)
            if not _contains(state, target):
                break
            source = _find(state, target)
            if state[source][-1] == target:
                break
            _transfer(state, source, target, actions, max_tiers, rng, deadlock)
        _retrieve(state, actions)
    if any(state):
        raise ValueError("echelon construction left containers in the yard")
    return actions


def _clear(state, target, actions, max_tiers, total, rng):
    limit = total * max(max_tiers, 1) * max(len(state), 1) + 5
    steps = 0
    while _contains(state, target):
        steps += 1
        if steps > limit:
            raise ValueError("echelon repair did not retrieve the target")
        _retrieve(state, actions)
        if not _contains(state, target):
            return
        source = _find(state, target)
        if state[source][-1] == target:
            _retrieve(state, actions)
            return
        _transfer(state, source, target, actions, max_tiers, rng, False)


def _transfer(state, source, target, actions, max_tiers, rng, deadlock):
    container = state[source][-1]
    destination = _destination(state, source, container, max_tiers, rng, deadlock)
    state[source].pop()
    state[destination].append(container)
    actions.append(("move", container, source, destination, target))
    _retrieve(state, actions)


def _retrieve(state, actions):
    rank = _echelon(state)
    progressed = True
    while progressed:
        progressed = False
        for index, stack in enumerate(state):
            if not stack or rank[stack[-1]] != 1:
                continue
            container = stack.pop()
            actions.append(("take", container, index))
            rank = _echelon(state)
            progressed = True
            break


def _target(state, rng):
    rank = _echelon(state)
    found = []
    for index, stack in enumerate(state):
        for position, container in enumerate(stack):
            if rank[container] != 1:
                continue
            bad = sum(
                1 for upper in range(position + 1, len(stack))
                if _is_bad(stack, upper)
            )
            non_bad = len(stack) - position - 1 - bad
            found.append((non_bad, bad, index, container))
    if not found:
        return None
    best = min(item[:2] for item in found)
    tied = [item for item in found if item[:2] == best]
    _non_bad, _bad, index, container = rng.choice(tied)
    return index, container


def _destination(state, source, container, max_tiers, rng, deadlock):
    occupied = [
        index for index, stack in enumerate(state)
        if index != source and stack and len(stack) < max_tiers
    ]
    empty = [
        index for index, stack in enumerate(state)
        if index != source and not stack
    ]

    def echelon(index):
        return min(_echelon(state)[item] for item in state[index])

    def same_group(index):
        rank = _echelon(state)
        group = container[0]
        values = [rank[item] for item in state[index] if item[0] == group]
        if not values:
            return None
        return min(values)

    def choose(indexes, key):
        scored = [(key(index), index) for index in indexes]
        winner = max(score for score, _index in scored)
        return rng.choice([index for score, index in scored if score == winner])

    if deadlock:
        preferred = [
            index for index in occupied
            if not _becomes_bad(state[index], container)
            and not _deadlock(state, source, index, container)
        ]
        if preferred:
            return choose(preferred, echelon)
    clean = [index for index in occupied if not _becomes_bad(state[index], container)]
    if clean:
        return choose(clean, echelon)
    ranked = [(same_group(index), index) for index in occupied]
    ranked = [(score, index) for score, index in ranked if score is not None]
    if ranked:
        return choose([index for _score, index in ranked], same_group)
    if empty:
        return rng.choice(empty)
    raise ValueError("no stack can accept the relocated container")


def _deadlock(state, source, destination, container):
    """True when placing ``container`` on ``destination`` creates a crossed pair."""
    trial = [list(stack) for stack in state]
    trial[source].pop()
    trial[destination].append(container)
    group, tier = container
    placed = len(trial[destination]) - 1
    if _is_bad(trial[destination], placed):
        return False
    for below in range(placed):
        other, other_tier = trial[destination][below]
        if other == group or _is_bad(trial[destination], below):
            continue
        for stack in trial:
            if stack is trial[destination]:
                continue
            for earlier in range(len(stack)):
                if stack[earlier][0] != group or stack[earlier][1] >= tier:
                    continue
                if _is_bad(stack, earlier):
                    continue
                for later in range(earlier + 1, len(stack)):
                    if stack[later][0] != other or stack[later][1] <= other_tier:
                        continue
                    if not _is_bad(stack, later):
                        return True
    return False


def _becomes_bad(stack, container):
    group, tier = container
    return any(item[0] == group and item[1] < tier for item in stack)


def _is_bad(stack, index):
    group, tier = stack[index]
    return any(item[0] == group and item[1] < tier for item in stack[:index])


def _echelon(state):
    grouped = {}
    for stack in state:
        for container in stack:
            grouped.setdefault(container[0], []).append(container[1])
    rank = {}
    for group, tiers in grouped.items():
        for place, tier in enumerate(sorted(tiers)):
            rank[(group, tier)] = place + 1
    return rank


def _replay(initial, actions, max_tiers):
    state = [list(stack) for stack in initial]
    for action in actions:
        if action[0] == "take":
            _container, container, source = action
            if not state[source] or state[source][-1] != container:
                raise ValueError("retrieval does not match the bay")
            state[source].pop()
            continue
        _kind, container, source, destination, _target = action
        if (
            source == destination
            or not state[source]
            or state[source][-1] != container
            or len(state[destination]) >= max_tiers
        ):
            raise ValueError("relocation does not match the bay")
        state[source].pop()
        state[destination].append(container)
    return state


def _contains(state, container):
    return any(container in stack for stack in state)


def _find(state, container):
    for index, stack in enumerate(state):
        if container in stack:
            return index
    return None


def _moves(actions):
    return sum(action[0] == "move" for action in actions)
