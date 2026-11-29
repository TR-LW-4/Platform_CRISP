"""
crane_time        Crane time of a move sequence.
"""

TROLLEY = 1.0     # time to move across one stack
HOIST = 1.0       # time to raise or lower one tier
HANDLE = 0.0      # fixed time to pick up or set down a container
LANE = -1         # position of the truck lane that retrieved containers go to


def crane_time(moves, max_tiers):
    total = 0.0
    position = LANE
    for move in moves:
        source, tier = move.source
        target, landing = move.destination if move.destination else (LANE, 0)
        total += abs(position - source) * TROLLEY            # 空载移动到源栈
        total += (max_tiers - tier) * HOIST * 2 + HANDLE     # 下降抓箱，再起升到安全高度
        total += abs(source - target) * TROLLEY              # 重载移动到目标栈或车道
        total += (max_tiers - landing) * HOIST * 2 + HANDLE  # 下降放箱，再起升
        position = target
    return total