"""Table 3 control. Can legal moves alone explain the model's shortest paths?"""
from collections import Counter, defaultdict
import random

from config import HOLDOUT_SEED, MAX_TOKENS, WALK_TRIALS, WALKS_PER_TRIAL
from method.constraints import steps
from method.grid import shortest


def random_walks(questions):
    """Stop at the first successful walk in each trial, even if a shorter one exists."""
    rng = random.Random(HOLDOUT_SEED + 1)
    results = defaultdict(Counter)
    for question in questions:
        world = question["world"]
        start, goal = tuple(world["start"]), tuple(world["goal"])
        neighbors = {pos: list(moves.values()) for pos, moves in steps(world).items()}
        optimum = len(shortest(world))
        counts = results[question["group"]]
        for _ in range(WALK_TRIALS):
            counts["trials"] += 1
            for _ in range(WALKS_PER_TRIAL):
                pos = start
                for length in range(1, MAX_TOKENS + 1):
                    pos = rng.choice(neighbors[pos])
                    if pos == goal:
                        break
                if pos == goal:
                    counts["success"] += 1
                    counts["optimal"] += length == optimum
                    break
    return results
