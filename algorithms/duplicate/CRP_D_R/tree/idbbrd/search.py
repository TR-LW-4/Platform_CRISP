"""
Iterative deepening branch-and-bound of Tanaka and Takii (2016). The target
number of relocations rises one at a time from LB4. Each round is a depth-first
search that only relocates containers above a current-group target, keeps a
single empty-stack destination, orders the children by LB4, and calls the
paper's greedy rule one relocation above the target.

Stack numbers are priorities. Equal numbers are one group: every top of the
current group is retrieved before the next relocation. Unique priorities are
the special case in which each group has one container.

------------------------------- Reference --------------------------------
S. Tanaka, K. Takii,
"A faster branch-and-bound algorithm for the block relocation problem",
IEEE Transactions on Automation Science and Engineering 13 (2016) 181–190.
------------------------------- Copyright --------------------------------
Copyright (c) 2026 LIACS, Leiden University.
Platform_CRISP is free for research use. Publications that use this
platform or its code should acknowledge "Platform_CRISP" and cite the
paper listed in the Reference section.
--------------------------------------------------------------------------
"""

from time import perf_counter

PRIORITY, STACKED, SPACE, SECOND, STACK = range(5)
_FAILED = 10000


class _State:
    __slots__ = ("blocks", "bi", "info", "lb1", "n_block")

    def __init__(self, blocks, bi, info, lb1, n_block):
        self.blocks = blocks
        self.bi = bi
        self.info = info
        self.lb1 = lb1
        self.n_block = n_block

    def copy(self):
        return _State(
            [list(stack) for stack in self.blocks],
            [list(row) for row in self.bi],
            [list(row) for row in self.info],
            self.lb1,
            self.n_block,
        )


def _cmp(left, right):
    if left[PRIORITY] != right[PRIORITY]:
        return -1 if left[PRIORITY] < right[PRIORITY] else 1
    if left[STACKED] != right[STACKED]:
        return -1 if left[STACKED] < right[STACKED] else 1
    if left[SPACE] != right[SPACE]:
        return 1 if left[SPACE] < right[SPACE] else -1
    if left[SECOND] != right[SECOND]:
        return -1 if left[SECOND] < right[SECOND] else 1
    if left[STACK] != right[STACK]:
        return -1 if left[STACK] < right[STACK] else 1
    return 0


def _sort_info(info):
    info.sort(key=lambda row: (row[PRIORITY], row[STACKED], -row[SPACE], row[SECOND], row[STACK]))


def _bubble_dest(info, index):
    """Reinsert a destination. Index 0, the source, stays put."""
    current = info[index]
    if current[STACKED] == 0:
        while index > 1 and _cmp(info[index - 1], current) > 0:
            info[index] = info[index - 1]
            index -= 1
    else:
        last = len(info) - 1
        while index < last and _cmp(info[index + 1], current) < 0:
            info[index] = info[index + 1]
            index += 1
    info[index] = current


def _bubble_front(info):
    current = info[0]
    index = 0
    last = len(info) - 1
    while index < last and _cmp(info[index + 1], current) < 0:
        info[index] = info[index + 1]
        index += 1
    info[index] = current


def _rotate_front(info, index):
    current = info[index]
    while index > 0:
        info[index] = info[index - 1]
        index -= 1
    info[0] = current


def _initial(stacks, max_tiers):
    present = [priority for stack in stacks for priority in stack]
    ground = (max(present) if present else 0) + 1
    blocks = [list(stack) for stack in stacks]
    bi = []
    info = []
    lb1 = 0
    for stack_index, stack in enumerate(blocks):
        minimum = second = ground
        row = [(ground, ground, 0)]
        for priority in stack:
            if minimum >= priority:
                if minimum > priority:
                    second = minimum
                    minimum = priority
                row.append((minimum, second, 0))
            else:
                old_minimum, old_second, stacked = row[-1]
                row.append((old_minimum, old_second, stacked + 1))
                lb1 += 1
        bi.append(row)
        height = len(stack)
        minimum, second, stacked = row[height]
        info.append([minimum, stacked, max_tiers - height, second, stack_index])
    _sort_info(info)
    return _State(blocks, bi, info, lb1, sum(len(stack) for stack in blocks)), ground


def _retrieve(state):
    info = state.info
    while state.n_block > 0 and info[0][STACKED] == 0:
        source = info[0][STACK]
        state.blocks[source].pop()
        state.bi[source].pop()
        minimum, second, stacked = state.bi[source][-1]
        state.n_block -= 1
        info[0][SPACE] += 1
        info[0][PRIORITY] = minimum
        info[0][SECOND] = second
        info[0][STACKED] = stacked
        _bubble_front(info)


def _place(state, index, block, parent_lb1):
    info = state.info
    destination = info[index][STACK]
    state.lb1 = parent_lb1 - 1
    info[index][SPACE] -= 1
    if info[index][PRIORITY] >= block:
        if info[index][PRIORITY] > block:
            info[index][SECOND] = state.bi[destination][-1][0]
            info[index][PRIORITY] = block
        info[index][STACKED] = 0
    else:
        state.lb1 += 1
        info[index][STACKED] += 1
    state.blocks[destination].append(block)
    state.bi[destination].append((info[index][PRIORITY], info[index][SECOND], info[index][STACKED]))
    _bubble_dest(info, index)


def _heuristic(state, status, max_tiers):
    """Additional relocations of the greedy rule, or None when it gives up."""
    n_stacks = len(state.info)
    total_space = max_tiers * n_stacks - state.n_block
    if status and total_space < state.info[0][SPACE] + state.info[0][STACKED]:
        return None
    work = state.copy()
    info = work.info
    moves = []
    remaining = work.n_block
    while remaining > 0:
        if total_space < info[0][SPACE] + info[0][STACKED]:
            if status:
                return None
            index = 1
            while index < n_stacks and info[index][PRIORITY] == info[0][PRIORITY]:
                if total_space >= info[index][SPACE] + info[index][STACKED]:
                    break
                index += 1
            if index == n_stacks or info[index][PRIORITY] != info[0][PRIORITY]:
                return None
            _rotate_front(info, index)
        status = False
        source = info[0][STACK]
        while info[0][STACKED] > 0:
            block = work.blocks[source].pop()
            work.bi[source].pop()
            index = n_stacks - 1
            while index > 0 and info[index][SPACE] == 0:
                index -= 1
            if index == 0:
                return None
            if info[index][PRIORITY] >= block:
                chosen = 1
                while chosen <= index:
                    if info[chosen][SPACE] > 0 and info[chosen][PRIORITY] >= block:
                        break
                    chosen += 1
                index = chosen
                if info[index][PRIORITY] > block:
                    info[index][SECOND] = info[index][PRIORITY]
                    info[index][PRIORITY] = block
                info[index][STACKED] = 0
            elif info[index][SPACE] == 1:
                chosen = index - 1
                while chosen >= 1 and info[chosen][SPACE] == 0:
                    chosen -= 1
                if chosen >= 1:
                    index = chosen
                info[index][STACKED] += 1
            else:
                info[index][STACKED] += 1
            destination = info[index][STACK]
            moves.append((source, destination))
            info[index][SPACE] -= 1
            work.blocks[destination].append(block)
            work.bi[destination].append(
                (info[index][PRIORITY], info[index][SECOND], info[index][STACKED])
            )
            _bubble_dest(info, index)
            info[0][SPACE] += 1
            info[0][STACKED] -= 1
        total_space += 1
        info[0][SPACE] += 1
        work.blocks[source].pop()
        work.bi[source].pop()
        minimum, second, stacked = work.bi[source][-1]
        info[0][PRIORITY] = minimum
        info[0][SECOND] = second
        info[0][STACKED] = stacked
        _bubble_front(info)
        remaining -= 1
    return moves


def _lb_sub(level, priorities, slots, extra, best, forced):
    if level == len(priorities):
        return extra
    index = 0
    while index < len(slots) and slots[index] < priorities[level]:
        index += 1
    if index < len(slots):
        previous = slots[index]
        slots[index] = priorities[level]
        best = _lb_sub(level + 1, priorities, slots, extra, best, forced)
        slots[index] = previous
        if best == 0:
            return 0
    if forced or index > 0:
        extra += 1
        if extra < best:
            best = _lb_sub(level + 1, priorities, slots, extra, best, forced)
    return best


def _retrieve_heights(state, info, heights, remaining):
    while remaining > 0 and info[0][STACKED] == 0:
        source = info[0][STACK]
        heights[source] -= 1
        minimum, second, stacked = state.bi[source][heights[source]]
        remaining -= 1
        info[0][SPACE] += 1
        info[0][PRIORITY] = minimum
        info[0][SECOND] = second
        info[0][STACKED] = stacked
        _bubble_front(info)
    return remaining


def _lower_bound(state, status, ground):
    """LB4. With repeated priorities this is the paper's LB4e."""
    n_stacks = len(state.info)
    heights = [len(stack) for stack in state.blocks]
    info = [list(row) for row in state.info]
    remaining = state.n_block
    bound = 0
    while remaining > 0:
        source = info[0][STACK]
        stacked = info[0][STACKED]
        highest = -1
        lowest = ground
        if status:
            same = 1
            status = False
        else:
            same = 1
            while same < n_stacks and info[same][PRIORITY] == info[0][PRIORITY]:
                highest = max(highest, info[same][SECOND])
                same += 1
        last = n_stacks - 1
        while last >= same:
            if info[last][SPACE] > 0:
                highest = max(highest, info[last][PRIORITY])
                break
            last -= 1
        flexible = []
        for _ in range(stacked):
            heights[source] -= 1
            priority = state.blocks[source][heights[source]]
            if highest < priority:
                bound += 1
            else:
                flexible.append(priority)
                lowest = min(lowest, priority)
        if len(flexible) > 1:
            slots = []
            anywhere = False
            unsorted = False
            for index in range(1, same):
                if info[index][SECOND] >= lowest:
                    slots.append(info[index][SECOND])
                    unsorted = True
                else:
                    anywhere = True
            for index in range(same, last + 1):
                if info[index][SPACE] > 0:
                    if info[index][PRIORITY] >= lowest:
                        slots.append(info[index][PRIORITY])
                    else:
                        anywhere = True
            if unsorted:
                slots.sort()
            bound += _lb_sub(0, flexible, slots, 0, len(flexible) - 1, anywhere)
        bound += stacked
        remaining -= stacked
        info[0][SPACE] += stacked
        info[0][STACKED] = 0
        remaining = _retrieve_heights(state, info, heights, remaining)
    return bound


class Search:
    """Optimal relocations ``[(source, destination), ...]``."""

    def __init__(self, stacks, max_tiers, time_limit):
        self.max_tiers = max_tiers
        self.time_limit = time_limit
        self.started = perf_counter()
        self.best = None
        self.ub = 0
        self.ground = 0
        self.path = []

    def _run_from(self, root):
        opening = _heuristic(root, False, self.max_tiers)
        if opening is not None:
            self.best = opening
        _retrieve(root)
        if root.n_block == 0:
            self.best = []
            return []
        bound = _lower_bound(root, False, self.ground)
        ceiling = len(self.best) if self.best is not None else _FAILED
        if bound < ceiling:
            target = bound
            while target < ceiling:
                self.ub = target
                if self._search(root, 1, False) == "time":
                    break
                ceiling = len(self.best) if self.best is not None else _FAILED
                target += 1
        if self.best is None:
            raise ValueError("the branch-and-bound found no feasible solution")
        return self.best

    def _expired(self):
        return self.time_limit > 0 and perf_counter() - self.started >= self.time_limit

    def _search(self, parent, level, fixed):
        if level > self.ub:
            return False
        if self._expired():
            return "time"
        priority = parent.info[0][PRIORITY]
        limit = 1 if fixed else len(parent.info)
        index = 0
        while index < limit and parent.info[index][PRIORITY] == priority:
            if len(parent.info) * self.max_tiers < parent.info[index][STACKED] + parent.info[index][SPACE]:
                index += 1
                continue
            base = parent.copy()
            _rotate_front(base.info, index)
            source = base.info[0][STACK]
            base.info[0][SPACE] += 1
            base.info[0][STACKED] -= 1
            digging = base.info[0][STACKED] != 0
            block = base.blocks[source].pop()
            base.bi[source].pop()
            children = []
            seen_empty = False
            for dest_index in range(1, len(base.info)):
                if base.info[dest_index][SPACE] == 0:
                    continue
                destination = base.info[dest_index][STACK]
                if not base.blocks[destination]:
                    if seen_empty:
                        continue
                    seen_empty = True
                if base.info[dest_index][PRIORITY] < block and level + parent.lb1 > self.ub:
                    continue
                child = base.copy()
                dest_priority = child.info[dest_index][PRIORITY]
                _place(child, dest_index, block, parent.lb1)
                self.path.append((source, destination))
                if not digging:
                    _retrieve(child)
                    if child.n_block == 0:
                        if self.best is None or len(self.path) < len(self.best):
                            self.best = list(self.path)
                        short = len(self.path) <= self.ub
                        self.path.pop()
                        if short:
                            return True
                        continue
                bound = _lower_bound(child, digging, self.ground)
                if bound + level > self.ub:
                    self.path.pop()
                    continue
                if bound + level == self.ub - 1:
                    extra = _heuristic(child, digging, self.max_tiers)
                    if extra is not None and (self.best is None or len(self.path) + len(extra) < len(self.best)):
                        self.best = self.path + extra
                        if len(self.best) <= self.ub:
                            self.path.pop()
                            return True
                self.path.pop()
                placed = len(children) - 1
                while placed >= 0 and (
                    children[placed][0] > bound
                    or (children[placed][0] == bound and children[placed][1] < dest_priority)
                ):
                    placed -= 1
                children.insert(placed + 1, (bound, dest_priority, destination, child))
            for bound, _, destination, child in children:
                if bound + level > self.ub:
                    continue
                self.path.append((source, destination))
                result = self._search(child, level + 1, digging)
                self.path.pop()
                if result:
                    return result
            index += 1
        return False


def run(stacks, max_tiers, time_limit):
    root, ground = _initial(stacks, max_tiers)
    search = Search(stacks, max_tiers, time_limit)
    search.ground = ground
    return search._run_from(root)
