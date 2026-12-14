"""Independent 6x6 route grader and seeded holdout constructor (standard library)."""

from collections import Counter, deque
from pathlib import Path
import hashlib
import argparse
import json
import random

HERE = Path(__file__).resolve().parent
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
CELLS = [(r, c) for r in range(6) for c in range(6)]
SEED = 20261205


def step(cell, action):
    dr, dc = MOVES[action]
    return cell[0] + dr, cell[1] + dc


def layout(world):
    return tuple(sorted(map(tuple, world["obstacles"])))


def shortest(world):
    start, goal = tuple(world["start"]), tuple(world["goal"])
    available = set(CELLS) - set(layout(world))
    todo = deque([(start, [])])
    seen = {start}
    while todo:
        cell, route = todo.popleft()
        if cell == goal:
            return route
        for action in MOVES:
            nxt = step(cell, action)
            if nxt in available and nxt not in seen:
                seen.add(nxt)
                todo.append((nxt, route + [action]))
    return None


def grade(world, route):
    actions = route.split() if isinstance(route, str) else route
    start, goal = tuple(world["start"]), tuple(world["goal"])
    walls = set(layout(world))
    visited = {start}
    pos, repeats, cause, bad_step = start, 0, None, None
    for index, action in enumerate(actions, 1):
        if action not in MOVES:
            cause = "illegal_action"
        else:
            nxt = step(pos, action)
            if nxt not in CELLS:
                cause = "boundary"
            elif nxt in walls:
                cause = "obstacle"
            else:
                pos = nxt
                repeats += pos in visited
                visited.add(pos)
        if cause:
            bad_step = index
            break
    if cause is None and pos != goal:
        cause, bad_step = "wrong_goal", len(actions) + 1
    return dict(success=cause is None, reason=cause, step=bad_step, repeats=repeats, length=len(actions))


def difficulty(world, length):
    dr, dc = (g - s for s, g in zip(world["start"], world["goal"]))
    vert = ["down" if dr > 0 else "up"] * abs(dr)
    horiz = ["right" if dc > 0 else "left"] * abs(dc)
    if grade(world, horiz + vert)["success"] or grade(world, vert + horiz)["success"]:
        return "A"
    return "B" if length == abs(dr) + abs(dc) else "C"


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


def known_layouts(root):
    used = set()
    raw = sorted((root / "raw").glob("*.json"))
    assert len(raw) == 4
    for name in raw:
        used.update(layout(w) for w in json.loads(name.read_bytes()))
    for folder in ["data", "data_preview"]:
        files = sorted((root / folder).glob("*.jsonl"))
        assert files
        for name in files:
            used.update(layout(json.loads(line)) for line in name.read_bytes().splitlines())
    return used


def construct(root):
    archived = json.loads((HERE / "excluded_layouts.json").read_bytes())
    used = {tuple(map(tuple, walls)) for walls in archived}
    assert len(used) == 832
    if root is not None:
        assert used == known_layouts(root), "Layout inventory differs from the original inputs"
    old_count = len(used)
    rng = random.Random(SEED)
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
    path = HERE / "questions.jsonl"
    payload = b"".join((json.dumps(r) + "\n").encode() for r in rows)
    assert payload == path.read_bytes(), "Questions differ from the frozen holdout"
    print(len(rows), "unique new layouts;", old_count, "excluded;", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part1", type=Path, help="Also verify exclusions against rebuilt Part 1 raw/data/data_preview"
    )
    construct(parser.parse_args().part1)
