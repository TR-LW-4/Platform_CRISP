"""
Branch and bound of Tanaka and Mizuno (2018). The target number of
relocations is raised one at a time from the root lower bound; each round is
a depth-first search that enumerates relocations in the order of the stack
list (stacks sorted by their minimum priority), prunes them with the three
reduction rules (combination, interchange, retrieval), bounds the children,
and calls the TM rule on the children one relocation above the target.

------------------------------- Reference --------------------------------
S. Tanaka, F. Mizuno,
"An exact algorithm for the unrestricted block relocation problem",
Computers & Operations Research 95 (2018) 12–31.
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
from algorithms.distinct.CRP_U.utility.lb.lb2_u import lb2_u
from algorithms.distinct.CRP_U.utility.lb.lb4_u import lb4_u
from algorithms.distinct.CRP_U.utility.operator import tm

BOUNDS = {2: lb2_u, 4: lb4_u}
MAX_N = 10000
INTERCHANGE = ((0, 1, 0, 0), (1, 1, 2, 1), (0, 2, 0, 0), (0, 1, 0, 0))
STACK, SPACE, LOW, STACKED = range(4)


class Node:
    """``info`` lists ``[stack, free tiers, minimum priority, containers above
    the minimum]`` in increasing order of minimum priority; ``bi[s][t]`` holds
    the last two values of stack ``s`` cut at height ``t``. ``modified[s]``
    is the time stack ``s`` last received (t), lost (MAX_N + t), or
    retrieved (t - MAX_N) a container; ``moved[p]`` is the last time
    container ``p`` was relocated."""

    __slots__ = ("info", "block", "bi", "modified", "moved", "n_block", "lb1", "lb")

    @classmethod
    def initial(cls, stacks, max_tiers):
        node = cls()
        ground = max(priority for stack in stacks for priority in stack) + 1
        node.block = [list(stack) for stack in stacks]
        node.bi = []
        node.info = []
        node.lb1 = 0
        for s, stack in enumerate(stacks):
            bi = [(ground, 0)]
            for priority in stack:
                low, stacked = bi[-1]
                if low >= priority:
                    bi.append((priority, 0))
                else:
                    bi.append((low, stacked + 1))
                    node.lb1 += 1
            node.bi.append(bi)
            node.info.append([s, max_tiers - len(stack), bi[-1][0], bi[-1][1]])
        node.info.sort(key=lambda entry: entry[LOW])
        node.modified = [0] * len(stacks)
        node.moved = [0] * ground
        node.n_block = sum(len(stack) for stack in stacks)
        node.lb = 0
        return node

    def stacks(self):
        return [list(stack) for stack in self.block]


def _when(modified):
    return (modified + MAX_N) % MAX_N


def heuristic(node, max_tiers, max_length):
    """Relocations ``(s, d, p)`` of the TM rule from ``node``, or None if
    they would be ``max_length`` or more."""
    stacks = node.stacks()
    moves = []
    while True:
        _retrieve(stacks)
        n_bad = lb1_u(stacks, max_tiers)
        if n_bad == 0:
            return moves
        if len(moves) + n_bad >= max_length:
            return None
        source, destination = tm.choose_move(stacks, max_tiers)
        priority = stacks[source].pop()
        stacks[destination].append(priority)
        moves.append((source, destination, priority))


def _retrieve(stacks):
    while any(stacks):
        target = min(min(stack) for stack in stacks if stack)
        source = next((stack for stack in stacks if stack and stack[-1] == target), None)
        if source is None:
            return
        source.pop()


class BBSearch:

    def __init__(self, stacks, max_tiers, lb=4, time_limit=0.0):
        self.stacks = [list(stack) for stack in stacks]
        self.n_stacks = len(stacks)
        self.max_tiers = max_tiers
        self.lb_kind = lb
        self.deadline = perf_counter() + time_limit if time_limit > 0 else None
        self.nodes = 0
        self.calls = 0
        self.timed_out = False
        self.root_lb = 0
        self.solution = []

    def run(self):
        """Relocations ``(s, d, p)`` of the best solution found."""
        root = Node.initial(self.stacks, self.max_tiers)
        start = heuristic(root, self.max_tiers, math.inf)
        if start is None:
            raise ValueError("the TM rule found no feasible solution")
        self.solution = start
        _retrieve_all(root, None, self.n_stacks, 0)
        self.nodes = 1
        if root.n_block == 0:
            return self.solution
        self.root_lb = self.initial_lb = self._bound(root, None)
        root.lb = self.root_lb
        self.hist = [root]
        self.partial = []
        self.ub = self.initial_lb
        while self.ub < len(self.solution):
            if self._bb(1) and self.timed_out:
                break
            self.initial_lb = 0
            self.ub += 1
        return self.solution

    def _bound(self, node, parent):
        if self.lb_kind == 1:
            return node.lb1
        if self.lb_kind == 4 and parent is not None and parent.lb - node.lb1 == 2:
            return node.lb1 + 1
        return BOUNDS[self.lb_kind](node.stacks(), self.max_tiers)

    def _bb(self, level):
        if level > self.ub:
            return False
        self.calls += 1
        if self.deadline is not None and self.calls % 1000 == 0 and perf_counter() >= self.deadline:
            self.timed_out = True
            return True

        n, ub = self.n_stacks, self.ub
        parent = self.hist[level - 1]
        info = parent.info
        modified, moved = parent.modified, parent.moved
        heights = [len(stack) for stack in parent.block]

        i = 0
        while i < n and heights[info[i][STACK]] > 0:
            i += 1
        max_index = i + 1 if i < n else n

        check = [0] * n
        preloc = [(-1, 0, 0)] * 3
        if level >= 2:
            for s in range(n):
                if modified[s] > MAX_N:
                    lv = modified[s] - MAX_N
                    dst = self.partial[lv - 1][1]
                    if modified[dst] == lv:
                        priority = self.hist[lv - 1].bi[s][-1][0]
                        if priority > preloc[0][0]:
                            preloc = [(priority, s, dst), preloc[0], preloc[1]]
                        elif priority > preloc[1][0]:
                            preloc = [preloc[0], (priority, s, dst), preloc[1]]
                        elif priority > preloc[2][0]:
                            preloc = [preloc[0], preloc[1], (priority, s, dst)]
            for rank, (priority, src, dst) in enumerate(preloc):
                if priority < 0:
                    break
                check[src] = check[dst] = rank + 1

        children = []
        for i in range(max_index):
            src = info[i][STACK]
            if heights[src] == 0:
                break
            reloc = parent.block[src][-1]
            low, stacked = parent.bi[src][-2]

            lv = moved[reloc]
            if lv > 0:
                if modified[self.partial[lv - 1][0]] == MAX_N + lv:
                    continue  # combination
                if self._combinable(info, modified, lv, src, heights[src], low):
                    continue  # combination

            cinfo = [entry[:] for entry in info]
            cinfo[i][SPACE] += 1
            cinfo[i][LOW] = low
            cinfo[i][STACKED] = stacked
            current, k = cinfo[i], i
            while k < n - 1 and cinfo[k + 1][LOW] < current[LOW]:
                cinfo[k] = cinfo[k + 1]
                k += 1
            cinfo[k] = current

            row = INTERCHANGE[check[src]]
            src_block = parent.block[src][:-1]
            src_bi = parent.bi[src][:-1]
            for j in range(max_index):
                dst = cinfo[j][STACK]
                if dst == src or cinfo[j][SPACE] == 0:
                    continue
                if _when(modified[dst]) < lv:
                    continue  # combination
                if info[i][LOW] < preloc[row[check[dst]]][0]:
                    continue  # interchange

                self.nodes += 1
                lb1 = parent.lb1 - (info[i][LOW] < reloc) + (cinfo[j][LOW] < reloc)
                if level + lb1 > ub:
                    continue

                child = Node()
                child.n_block = parent.n_block
                child.lb1 = lb1
                child.modified = list(modified)
                child.modified[src] = MAX_N + level
                child.modified[dst] = level
                child.moved = list(moved)
                child.moved[reloc] = level
                ninfo = [entry[:] for entry in cinfo]
                ninfo[j][SPACE] -= 1
                if ninfo[j][LOW] >= reloc:
                    ninfo[j][LOW] = reloc
                    ninfo[j][STACKED] = 0
                    current, k = ninfo[j], j
                    while k > 1 and ninfo[k - 1][LOW] > current[LOW]:
                        ninfo[k] = ninfo[k - 1]
                        k -= 1
                    ninfo[k] = current
                else:
                    ninfo[j][STACKED] += 1
                    current = ninfo[j]
                child.info = ninfo
                child.block = list(parent.block)
                child.block[src] = src_block
                child.block[dst] = parent.block[dst] + [reloc]
                child.bi = list(parent.bi)
                child.bi[src] = src_bi
                child.bi[dst] = parent.bi[dst] + [(current[LOW], current[STACKED])]

                del self.partial[level - 1:]
                self.partial.append((src, dst, reloc))

                if cinfo[0][STACKED] == 0:
                    if _retrieve_all(child, self.partial, n, level):
                        continue  # retrieval
                    if child.n_block == 0:
                        self.solution = list(self.partial)
                        return True

                lb = self._bound(child, parent)
                child.lb = lb
                if level + lb > ub:
                    continue

                if level + lb == ub - 1 or (self.lb_kind != 1 and level + lb1 < self.initial_lb):
                    moves = heuristic(child, self.max_tiers, len(self.solution) - level)
                    if moves is not None:
                        self.solution = self.partial + moves
                        if len(self.solution) <= ub:
                            return True

                k = len(children) - 1
                while k >= 0 and (children[k][0] > lb or (children[k][0] == lb and children[k][1] < cinfo[j][LOW])):
                    k -= 1
                children.insert(k + 1, (lb, cinfo[j][LOW], src, dst, reloc, child))

        for lb, _, src, dst, reloc, child in children:
            if lb + level > ub:
                continue
            del self.partial[level - 1:]
            self.partial.append((src, dst, reloc))
            self.hist[level:] = [child]
            if self._bb(level + 1):
                return True
        return False

    def _combinable(self, info, modified, lv, src, height, low):
        """Combination rule: the container on ``src``, last relocated at
        ``lv``, could have been sent directly to a stack untouched since."""
        n = self.n_stacks
        if modified[src] != lv:
            return any(info[j][SPACE] > 0 and _when(modified[info[j][STACK]]) < lv
                       for j in range(n - 1, -1, -1))
        if height > 1:
            j = n - 1
            while info[j][LOW] > low:
                if info[j][SPACE] > 0 and _when(modified[info[j][STACK]]) < lv:
                    return True
                j -= 1
        return False


def _retrieve_all(node, partial, n, n_relocation):
    """Retrieve every retrievable container of ``node``; with ``partial``
    given, True if the retrieval rule shows the node is dominated."""
    info = node.info
    while info[0][STACKED] == 0 and node.n_block > 0:
        src = info[0][STACK]
        priority = node.block[src][-1]
        node.block[src] = node.block[src][:-1]
        node.bi[src] = node.bi[src][:-1]
        low, stacked = node.bi[src][-1]
        if partial is not None:
            lv = node.moved[priority]
            if lv > 0:
                if node.modified[partial[lv - 1][0]] == MAX_N + lv:
                    return True
                if node.modified[src] != lv:
                    for i in range(n - 1, 0, -1):
                        if info[i][SPACE] > 0 and _when(node.modified[info[i][STACK]]) < lv:
                            return True
                elif node.block[src]:
                    i = n - 1
                    while info[i][LOW] > low:
                        if info[i][SPACE] > 0 and _when(node.modified[info[i][STACK]]) < lv:
                            return True
                        i -= 1
            node.modified[src] = n_relocation - MAX_N
        node.n_block -= 1
        info[0][SPACE] += 1
        info[0][LOW] = low
        info[0][STACKED] = stacked
        current, i = info[0], 0
        while i < n - 1 and info[i + 1][LOW] < current[LOW]:
            info[i] = info[i + 1]
            i += 1
        info[i] = current
    return False
