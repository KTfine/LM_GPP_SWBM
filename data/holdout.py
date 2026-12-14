"""Recreate Table 3's independent grids from their excluded obstacle layouts."""
from collections import Counter
import json
import random

from config import DATA, HOLDOUT_SEED, OUTPUT
from experiments.files import write_rows
from method.grid import DELTAS as MOVES, fixed, grade, shortest

CELLS = [(r, c) for r in range(6) for c in range(6)]


def difficulty(world, length):
    if any(grade(world, fixed(world, order))["success"] for order in (True, False)):
        return "A"
    return "B" if length == len(fixed(world)) else "C"


def drafts(rng, world, reference):
    # The paired double retains the first substitution and changes a different index.
    while True:
        i, j = rng.sample(range(len(reference)), 2)
        single = reference.copy()
        single[i] = rng.choice([a for a in MOVES if a != reference[i]])
        double = single.copy()
        double[j] = rng.choice([a for a in MOVES if a != reference[j]])
        if not grade(world, single)["success"] and not grade(world, double)["success"]:
            return " ".join(single), " ".join(double)


def construct():
    archived = json.loads((DATA / "excluded_layouts.json").read_bytes())
    used = {tuple(map(tuple, walls)) for walls in archived}
    rng = random.Random(HOLDOUT_SEED)
    rows = []
    for group, quotas, counts in [
        ("regular", {"A": 32, "B": 24, "C": 24}, (1, 5)),
        ("stress", {"C": 20}, (8, 14)),
    ]:
        filled = Counter()
        while any(filled[k] < n for k, n in quotas.items()):
            walls = sorted(rng.sample(CELLS, rng.randint(*counts)))
            if tuple(walls) in used:
                continue
            start, goal = rng.sample([c for c in CELLS if c not in walls], 2)
            world = dict(start=start, goal=goal, obstacles=walls)
            route = shortest(world)
            if not route or len(route) < 2:
                continue
            category = difficulty(world, len(route))
            if filled[category] >= quotas.get(category, 0):
                continue
            l1 = sum(abs(a - b) for a, b in zip(start, goal))
            if group == "stress" and (len(route) < 10 or len(route) - l1 < 4):
                continue
            used.add(tuple(walls))
            filled[category] += 1
            single, double = drafts(rng, world, route)
            rows.append(
                dict(
                    id=f"{group}-{category}-{filled[category]:02}",
                    group=group,
                    difficulty=category,
                    world=world,
                    single=single,
                    double=double,
                )
            )
    return rows


if __name__ == "__main__":
    write_rows(OUTPUT / "holdout_maps.jsonl", construct())
