"""
Move        One crane operation.

Move properties:
    container    <int>                 the container that is moved
    source       <(int, int)>          (stack, tier) it is taken from
    destination  <(int, int) | None>   (stack, tier) it lands on; None for a retrieval
"""


class Move:

    def __init__(self, container, source, destination):
        self.container = container
        self.source = source
        self.destination = destination

    def __repr__(self):
        return f"Move({self.container}: {self.source} -> {self.destination})"