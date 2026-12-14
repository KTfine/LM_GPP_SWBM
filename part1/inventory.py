"""Inventory original reachable templates before emitting model examples."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from grid import RAW, DELTAS, execute, fixed, shortest

ROOT = Path(__file__).resolve().parent
SEED = 405106
SOURCES = [
    "1goals_unseen_6x6.json",
    "1_train_set_6x6.json",
    "1dev_set_6x6.json",
    "1_goals_test_seen_6x6.json",
]
REVISION = "5fd0376fc50ae9860bc986085165ebac5675fd44"
PROTOCOL = "abc-cross-v1-diag8"


def route_facts(row, path):
    """Classify any original or modified solvable map using both fixed paths."""
    assert path and execute(row, path)["success"]
    horizontal = fixed(row)
    hv = execute(row, horizontal)["success"]
    vh = execute(row, fixed(row, False))["success"]
    distance = len(path)
    manhattan = len(horizontal)
    assert distance >= manhattan
    difficulty = "A" if hv or vh else "B" if distance == manhattan else "C"
    return dict(
        reference=path,
        distance=distance,
        manhattan=manhattan,
        difficulty=difficulty,
        horizontal_first_success=hv,
        vertical_first_success=vh,
        both_fixed_fail=not (hv or vh),
        legal_first_steps=[a for a in DELTAS if execute(row, [a])["feasible"]],
    )


def layout_id(obstacles):
    signature = json.dumps([6, 6, sorted(obstacles)], separators=(",", ":"))
    return hashlib.sha256(signature.encode()).hexdigest()[:20]


def summarize(rows):
    groups = {}
    for key in "ABC":
        selected = [r for r in rows if r["difficulty"] == key]
        groups[key] = dict(
            n=len(selected),
            layouts=len({r["layout_id"] for r in selected}),
            length_counts=dict(sorted(Counter(r["distance"] for r in selected).items())),
            fixed_outcomes=dict(
                Counter(
                    ("both" if r["vertical_first_success"] else "hv_only")
                    if r["horizontal_first_success"]
                    else ("vh_only" if r["vertical_first_success"] else "neither")
                    for r in selected
                )
            ),
            both_fixed_fail=sum(r["both_fixed_fail"] for r in selected),
        )
    return groups


def pairs(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row["start"]), tuple(row["goal"])].append(row)
    return [
        (a, b)
        for group in groups.values()
        for a, b in combinations(group, 2)
        if a["layout_id"] != b["layout_id"]
        and not set(a["legal_first_steps"]) & set(b["legal_first_steps"])
    ]


def load_inventory():
    counts = Counter()
    unique = {}
    test_layouts = set()
    for name in SOURCES:
        for i, item in enumerate(json.loads((RAW / name).read_bytes())):
            counts["raw"] += 1
            obs = sorted(item["obstacles"])
            key = layout_id(obs)
            if name == SOURCES[0]:
                test_layouts.add(key)
            start, goal = item["start"], item["goals"][0]
            identity = (key, tuple(start), tuple(goal))
            if identity in unique:
                counts["duplicate"] += 1
                continue
            row = dict(layout_id=key, start=start, goal=goal, obstacles=obs, source=name, source_index=i)
            path = shortest(row)
            if not path:
                counts["unreachable_or_zero"] += 1
                continue
            row.update(route_facts(row, path))
            unique[identity] = row
    remaining = sorted({r["layout_id"] for r in unique.values()} - test_layouts)
    random.Random(SEED).shuffle(remaining)
    dev = set(remaining[: max(1, round(len(remaining) * 0.15))])
    pools = {name: [] for name in ("train", "dev", "test")}
    for row in unique.values():
        pool = "test" if row["layout_id"] in test_layouts else "dev" if row["layout_id"] in dev else "train"
        pools[pool].append(row)
    pair_types = {
        k: Counter("".join(sorted([a["difficulty"], b["difficulty"]])) for a, b in pairs(v))
        for k, v in pools.items()
    }
    stats = dict(
        counts=counts,
        pools={k: summarize(v) for k, v in pools.items()},
        strict_pairs={k: sum(v.values()) for k, v in pair_types.items()},
        strict_pair_strata=pair_types,
    )
    return pools, stats


if __name__ == "__main__":
    _, stats = load_inventory()
    print(json.dumps(stats, indent=2))
