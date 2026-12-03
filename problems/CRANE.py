"""
Crane time of a finished move sequence.

Two fixed measures from Voß and Schwarze (2019). f2 counts horizontal
travel and one handling. f2vert adds the vertical travel of the spreader.
A move's stack index is 0-based, so the formulas add one and treat the
truck as stack 0. Tiers are already 1-based.
"""

TS = 1.2       # seconds to cross one stack
TPP = 30.0     # seconds to pick up and set down, used by f2
TR0 = 2.59     # empty spreader, seconds per tier
TR1 = 5.18     # loaded spreader, seconds per tier
HOUT = 1.5     # truck height, in tiers, used when a container leaves


def crane_times(moves, max_tiers):
    """Return ``(f2, f2vert)`` in seconds."""
    f2 = 0.0
    vertical = 0.0
    safe = 2.0 * (max_tiers + 1)
    spreader = TR0 + TR1
    for move in moves:
        source, from_tier = move.source
        origin = source + 1
        if move.destination is None:
            travel = 2.0 * TS * origin
            depth = safe - from_tier - HOUT
        else:
            target, to_tier = move.destination
            travel = 2.0 * TS * abs(origin - (target + 1))
            depth = safe - from_tier - to_tier
        f2 += travel + TPP
        vertical += travel + depth * spreader
    return f2, vertical
