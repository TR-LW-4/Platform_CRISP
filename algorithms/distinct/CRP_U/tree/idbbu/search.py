"""
Iterative deepening branch and bound of Jin and Tanaka (2023). The bound is
raised one relocation at a time from LB-TS. Each node enumerates relocations
in stack order, filters them with the eleven dominance rules (TA, TB, TC, IB,
RA, RB, EA, SA, SB, SC, SD), bounds the children with LB-TS, and probes the
children one relocation above the bound with the JZW and SM-2 rules.

------------------------------- Reference --------------------------------
B. Jin, S. Tanaka,
"An exact algorithm for the unrestricted container relocation problem with
 new lower bounds and dominance rules",
European Journal of Operational Research 304 (2023) 494–514.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

import math
from time import perf_counter

from algorithms.distinct.CRP_U.utility.lb.lb1_u import lb1_u
from algorithms.distinct.CRP_U.utility.lb.lb5_u import lb5_u
from algorithms.distinct.CRP_U.utility.operator import jzw, sm2

NEVER, MOVE_OUT, MOVE_IN, RETRIEVE = range(4)


class State:
    """Each stack is a list of slots ``(p, q, b, l)``: priority, smallest
    priority at or below, number of consecutive badly placed containers, and
    the time the container was put there. Slot 0 is the ground."""

    __slots__ = ("cols", "n_blocks", "n_bad", "change_time", "change_type", "out_time", "in_time")

    @classmethod
    def initial(cls, stacks):
        state = cls()
        ground = max(priority for stack in stacks for priority in stack) + 1
        state.cols = []
        state.n_bad = 0
        for stack in stacks:
            col = [(ground, ground, 0, 0)]
            for priority in stack:
                col.append(_slot(col[-1], priority, 0))
                state.n_bad += col[-1][2] > 0
            state.cols.append(col)
        state.n_blocks = sum(len(stack) for stack in stacks)
        n_stacks = len(stacks)
        state.change_time = [0] * n_stacks
        state.change_type = [NEVER] * n_stacks
        state.out_time = [0] * n_stacks
        state.in_time = [0] * n_stacks
        return state

    def copy(self):
        state = State()
        state.cols = list(self.cols)
        state.n_blocks = self.n_blocks
        state.n_bad = self.n_bad
        state.change_time = list(self.change_time)
        state.change_type = list(self.change_type)
        state.out_time = list(self.out_time)
        state.in_time = list(self.in_time)
        return state

    def stacks(self):
        return [[slot[0] for slot in col[1:]] for col in self.cols]

    def target(self):
        return min(range(len(self.cols)), key=lambda s: (self.cols[s][-1][1], self.cols[s][-1][2]))

    def retrievable(self):
        return self.n_blocks > 0 and self.cols[self.target()][-1][2] == 0

    def move_out(self, s, time):
        col = self.cols[s]
        if col[-1][2] > 0:
            self.n_bad -= 1
        self.cols[s] = col[:-1]
        self.change_time[s] = time
        self.change_type[s] = MOVE_OUT
        self.out_time[s] = time

    def move_in(self, d, priority, time):
        slot = _slot(self.cols[d][-1], priority, time)
        if slot[2] > 0:
            self.n_bad += 1
        self.cols[d] = self.cols[d] + [slot]
        self.change_time[d] = time
        self.change_type[d] = MOVE_IN
        self.in_time[d] = time

    def retrieve(self, time):
        s = self.target()
        self.cols[s] = self.cols[s][:-1]
        self.n_blocks -= 1
        self.change_time[s] = time
        self.change_type[s] = RETRIEVE


def _slot(below, priority, time):
    if priority <= below[1]:
        return (priority, priority, 0, time)
    return (priority, below[1], below[2] + 1, time)


def probe(state, rule, max_tiers, length, max_length):
    """Relocations ``(p, s, d)`` of ``rule`` from ``state`` until no container
    is badly placed, or None if they would exceed ``max_length - length``."""
    if length + state.n_bad > max_length:
        return None
    stacks = state.stacks()
    moves = []
    while True:
        _retrieve(stacks)
        n_bad = lb1_u(stacks, max_tiers)
        if n_bad == 0:
            return moves
        if length + len(moves) + n_bad > max_length:
            return None
        move = rule.choose_move(stacks, max_tiers)
        if move is None:
            return None
        source, destination = move
        priority = stacks[source].pop()
        stacks[destination].append(priority)
        moves.append((priority, source, destination))


def _retrieve(stacks):
    while any(stacks):
        target = min(min(stack) for stack in stacks if stack)
        source = next((stack for stack in stacks if stack and stack[-1] == target), None)
        if source is None:
            return
        source.pop()


class IDBBSearch:

    def __init__(self, stacks, max_tiers, time_limit=0.0):
        self.stacks = [list(stack) for stack in stacks]
        self.n_stacks = len(stacks)
        self.max_tiers = max_tiers
        self.deadline = perf_counter() + time_limit if time_limit > 0 else None
        self.nodes = 0
        self.probes = 0
        self.timed_out = False
        self.root_lb = self.best_lb = self.best_ub = 0
        self.best_sol = []

    def run(self):
        """Relocations ``(p, s, d)`` of the best solution, or None if the
        layout has no feasible solution."""
        root = State.initial(self.stacks)
        while root.retrievable():
            root.retrieve(0)
        if root.n_blocks == 0:
            return []
        by_jzw = probe(root, jzw, self.max_tiers, 0, math.inf)
        by_sm2 = probe(root, sm2, self.max_tiers, 0, math.inf)
        if by_jzw is None and by_sm2 is None:
            return None
        if by_sm2 is None or (by_jzw is not None and len(by_jzw) < len(by_sm2)):
            self.best_sol = by_jzw
        else:
            self.best_sol = by_sm2
        self.best_ub = len(self.best_sol)
        self.root_lb = self.best_lb = lb5_u(root.stacks(), self.max_tiers)
        self.path = [None] * self.best_ub
        self.hist = [None] * (self.best_ub + 1)
        self.hist[0] = (self.root_lb, root)
        while self.best_lb < self.best_ub:
            if self._search(0):
                break
            self.best_lb += 1
        return self.best_sol

    def _search(self, level):
        self.nodes += 1
        if self.deadline is not None and self.nodes % 1000 == 0 and perf_counter() >= self.deadline:
            self.timed_out = True
            return True

        n_stacks, max_tiers = self.n_stacks, self.max_tiers
        path, hist = self.path, self.hist
        curr_lb, curr = hist[level]
        cols = curr.cols
        h = [len(col) - 1 for col in cols]
        top_q = [col[-1][1] for col in cols]
        change_time, change_type = curr.change_time, curr.change_type

        min_last_change_left = [0] * n_stacks
        temp = math.inf
        for s in range(n_stacks):
            min_last_change_left[s] = temp
            if h[s] < max_tiers and temp > change_time[s]:
                temp = change_time[s]

        max_last_move_out_right = [0] * n_stacks
        temp = 0
        for s in range(n_stacks - 1, -1, -1):
            max_last_move_out_right[s] = temp
            temp = max(temp, curr.out_time[s])

        min_prio = min(top_q)
        group_src = {}
        max_group_src_right = [0] * n_stacks
        for s in range(n_stacks - 1, -1, -1):
            max_group_src_right[s] = 0 if h[s] == 0 else group_src.get(cols[s][-1][0], 0)
            if change_type[s] == MOVE_OUT:
                k = change_time[s]
                pk = path[k - 1][0]
                if pk > min_prio and group_src.get(pk, 0) < k:
                    group_src[pk] = k

        open_stacks = sorted((s for s in range(n_stacks) if h[s] < max_tiers),
                             key=lambda s: (top_q[s], cols[s][-1][2]))
        s_max = open_stacks[-1] if open_stacks else -1
        s_sec = open_stacks[-2] if len(open_stacks) > 1 else -1

        branches = []
        for sn in range(n_stacks):
            if h[sn] == 0 or curr.n_blocks - h[sn] == (n_stacks - 1) * max_tiers:
                continue
            pn, q_sn, _, lv = cols[sn][-1]
            was_bad = pn > q_sn

            to_be_bad = pn > top_q[s_max] or (sn == s_max and s_sec != -1 and pn > top_q[s_sec])
            if (level + 1 + curr_lb - was_bad + to_be_bad
                    - (curr_lb > curr.n_bad and (not was_bad or to_be_bad)) > self.best_lb):
                continue

            if lv > 0:
                sk = path[lv - 1][1]
                if change_time[sk] == lv and change_type[sk] == MOVE_OUT:
                    continue  # TA

            if min_last_change_left[sn] < lv:
                continue  # TC

            if change_time[sn] < max_group_src_right[sn]:
                continue  # SC

            max_group_dst_right = [0] * n_stacks
            temp = 0
            for d in range(n_stacks - 1, -1, -1):
                max_group_dst_right[d] = temp
                if change_type[d] == MOVE_IN:
                    k = change_time[d]
                    if path[k - 1][0] == pn and temp < k:
                        temp = k

            first_empty = True
            for dn in range(n_stacks):
                if dn == sn or h[dn] == max_tiers:
                    continue
                path[level] = (pn, sn, dn)

                q_dn = top_q[dn]
                becomes_bad = pn > q_dn
                if curr.n_bad - was_bad + becomes_bad == 0:
                    self.best_ub = level + 1
                    self.best_sol = path[:level + 1]
                    return True

                if h[dn] == 0:
                    if not first_empty:
                        continue  # EA
                    first_empty = False

                if change_time[dn] < lv:
                    continue  # TB

                if (change_time[sn] < max_last_move_out_right[sn]
                        and change_time[dn] < max_last_move_out_right[sn]):
                    continue  # IB

                if change_type[dn] == MOVE_OUT:
                    k = change_time[dn]
                    pk, _, dk = path[k - 1]
                    if pk == pn:
                        if change_time[sn] < k:
                            continue  # SA
                        if change_time[dk] == k:
                            continue  # SB

                if change_time[dn] < max_group_dst_right[dn]:
                    continue  # SD

                if (level + 1 + curr_lb - was_bad + becomes_bad
                        - (curr_lb > curr.n_bad and (not was_bad or becomes_bad)) > self.best_lb):
                    continue

                child = curr.copy()
                child.move_out(sn, level + 1)
                child.move_in(dn, pn, level + 1)
                if self._dominated_retrieval(child, level):
                    continue  # RA or RB

                child_lb = lb5_u(child.stacks(), max_tiers)
                if level + 1 + child_lb > self.best_lb:
                    continue

                if level + 1 + child_lb == self.best_lb - 1:
                    self.probes += 1
                    for rule in (jzw, sm2):
                        moves = probe(child, rule, max_tiers, level + 1, self.best_ub - 1)
                        if moves is not None:
                            self.best_ub = level + 1 + len(moves)
                            self.best_sol = path[:level + 1] + moves
                            if self.best_lb == self.best_ub:
                                return True

                branches.append((child_lb, -q_dn, q_sn, pn, sn, dn, child))

        branches.sort(key=lambda branch: branch[:3])
        for child_lb, _, _, pn, sn, dn, child in branches:
            path[level] = (pn, sn, dn)
            hist[level + 1] = (child_lb, child)
            if self._search(level + 1):
                return True
        return False

    def _dominated_retrieval(self, child, level):
        """Retrieve what ``child`` can; True if a retrieval shows the node is
        dominated by rule RA or RB."""
        max_tiers = self.max_tiers
        while child.retrievable():
            s_min = child.target()
            priority, _, _, k = child.cols[s_min][-1]
            if k > 0:
                sk = self.path[k - 1][1]
                before = self.hist[k - 1][1].cols
                if (child.out_time[sk] == k and child.in_time[sk] < k
                        and before[sk][-1][1] == priority):
                    return True  # RA
                for d in range(s_min):
                    if (len(before[d]) - 1 < max_tiers and child.out_time[d] < k
                            and child.in_time[d] < k and before[d][-1][1] >= priority):
                        return True  # RB
            child.retrieve(level + 1)
        return False
