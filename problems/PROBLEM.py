class BaseProblem:
    """
    BaseProblem        The parent class of problems.


    BaseProblem properties:
        num_bays        <int>   number of bays
        num_rows        <int>   number of rows
        max_tiers       <int>   maximum tier of a stack
        num_containers  <int>   number of containers
        stacks          <list>  initial stacks, bottom to top
        retrieval_order  <list>  retrieval order of this layout
       
       
    BaseProblem methods:
        __init__    store the parameters of this run set by the user
       
    """

    def __init__(self, **data):
        self.num_bays = data.pop("num_bays", 1)
        self.num_rows = data.pop("num_rows", 1)
        self.max_tiers = data.pop("max_tiers", 1)
        self.num_containers = data.pop("num_containers", 0)
        stacks = data.pop("stacks", None)
        retrieval_order = data.pop("retrieval_order", None)
        self.stacks = [] if stacks is None else stacks
        self.retrieval_order = [] if retrieval_order is None else retrieval_order
        for name, value in data.items():
            setattr(self, name, value)


