"""CPU-only scoring from route strings. No dependency on the project's executor."""

from collections import Counter, defaultdict
import hashlib
import json
import random
from statistics import mean, median
from map_audit import CELLS, HERE, MOVES, SEED, grade, layout, shortest, step


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def measure(world, route, optimum):
    result = grade(world, route)
    result["optimum"] = optimum
    result["extra"] = result["length"] - optimum if result["success"] else None
    assert result["extra"] is None or result["extra"] >= 0 and result["extra"] % 2 == 0
    return result


def summary(items):
    ok = [v for v in items if v["success"]]
    extras = [v["extra"] for v in ok]
    return dict(
        n=len(items),
        success=len(ok),
        shortest=extras.count(0),
        within_two=sum(e <= 2 for e in extras),
        excess_histogram=dict(sorted(Counter(extras).items())),
        mean_excess=mean(extras) if ok else None,
        median_excess=median(extras) if ok else None,
        mean_length_ratio=mean(v["length"] / v["optimum"] for v in ok) if ok else None,
        successes_with_revisit=sum(v["repeats"] > 0 for v in ok),
        failures=dict(Counter(v["reason"] for v in items if not v["success"])),
    )


def first_success(world, pool):
    for i, c in enumerate(pool, 1):
        assert c["rank"] == i
        if c["alive"] and grade(world, c["text"])["success"]:
            return i
    return 1


def original():
    path = HERE.parent / "advanced/results/test.pools.jsonl"
    groups = defaultdict(list)
    with path.open("rb") as source:
        for line in source:
            r = json.loads(line)
            w, kind, draft = r["world"], r["group"], r["draft"]
            solution = shortest(w)
            assert len(solution) == r["distance"]
            valid = grade(w, draft)["success"]
            if valid and kind != "generated":
                continue
            assert valid == (not r["arms"])
            final = draft
            if not valid:
                arm = r["arms"]["goal_eos4"]
                idx = first_success(w, arm["pool"])
                assert idx == arm["selected"]
                final = arm["pool"][idx - 1]["text"]
            for name, out in (("direct", draft), ("greedy", r["greedy"]), ("final", final)):
                groups[f"{kind}/{name}"].append(measure(w, out, len(solution)))
    return {k: summary(v) for k, v in groups.items()}


def random_controls(questions, trials=200):
    # Each trial gets four independent legal walks. Stop each walk at first goal hit.
    # Submit the first success in draw order, or the first walk if all four fail.
    rng = random.Random(SEED + 1)
    counts = defaultdict(Counter)
    for q in questions:
        w, key = q["world"], q["group"]
        start, goal = tuple(w["start"]), tuple(w["goal"])
        cells = set(CELLS) - set(layout(w))
        neighbors = {c: [step(c, a) for a in MOVES if step(c, a) in cells] for c in cells}
        optimum = len(shortest(w))
        for _ in range(trials):
            counts[key]["trials"] += 1
            for _ in range(4):
                c = start
                for length in range(1, 65):
                    c = rng.choice(neighbors[c])
                    if c == goal:
                        break
                if c == goal:
                    counts[key]["arrived"] += 1
                    counts[key]["shortest"] += length == optimum
                    counts[key]["within_two"] += length <= optimum + 2
                    break
    return {k: dict(v) for k, v in counts.items()}


def score_task(question, task, event, distance):
    """Check the feedback and selected candidate, then grade the three submitted routes."""
    world = question["world"]
    draft = measure(world, event["draft"], distance)
    if task != "generation":
        assert event["draft"] == question[task] and not draft["success"]
    if draft["success"]:
        assert event["feedback"] == "valid"
        assert event["draft"] == event["greedy"] == event["final"]
    else:
        assert event["feedback"] == f"invalid | step={draft['step']} | reason={draft['reason']}"
        selected_rank = first_success(world, event["pool"])
        assert selected_rank == event["rank"]
        assert event["pool"][selected_rank - 1]["text"] == event["final"]
    return {
        "draft": draft,
        "greedy": measure(world, event["greedy"], distance),
        "final": measure(world, event["final"], distance),
    }


def new_scores(questions, predictions):
    """Group scores by map difficulty, task and method, keeping failed model drafts identifiable."""
    groups, details = defaultdict(list), []
    assert len(questions) == len(predictions) == len({layout(q["world"]) for q in questions}) == 100
    for q, result in zip(questions, predictions, strict=True):
        assert q["id"] == result["id"]
        world, group = q["world"], q["group"]
        optimal_route = shortest(world)
        distance = len(optimal_route)
        row = dict(
            id=q["id"], group=group, world=world, bfs=" ".join(optimal_route), distance=distance, routes={}
        )
        for task in ("generation", "single", "double"):
            event = result[task]
            grades = score_task(q, task, event, distance)
            for method, route_grade in grades.items():
                row["routes"][task + "/" + method] = dict(text=event[method], **route_grade)
                for stratum in (group, group + "_" + q["difficulty"]):
                    groups[f"{stratum}/{task}/{method}"].append(route_grade)
            if task == "generation" and not grades["draft"]["success"]:
                for method in ("greedy", "final"):
                    groups[f"{group}/own_failed/{method}"].append(grades[method])
        details.append(row)
    write_or_check(HERE / "graded.jsonl", details, jsonl=True)
    return {k: summary(v) for k, v in groups.items()}


def write_or_check(path, data, jsonl=False):
    if path.exists():
        saved = lines(path) if jsonl else json.loads(path.read_bytes())
        assert saved == json.loads(json.dumps(data)), path
        return
    text = "".join(json.dumps(row) + "\n" for row in data) if jsonl else json.dumps(data, indent=2) + "\n"
    path.write_bytes(text.encode())


if __name__ == "__main__":
    questions = HERE / "questions.jsonl"
    assert (
        hashlib.sha256(questions.read_bytes()).hexdigest()
        == "706e2cebcb7b4e2dc91d4cb7eaeb2596b2d06e2f76c625f6304b780f8a08d426"
    )
    q = lines(questions)
    output = dict(
        regular_test=original(),
        random_walk=random_controls(q),
        holdout=new_scores(q, lines(HERE / "predictions.jsonl")),
    )
    write_or_check(HERE / "summary.json", output)
    for group in ("regular", "stress"):
        for task in ("generation", "single", "double"):
            result = output["holdout"][f"{group}/{task}/final"]
            print(group, task, f"arrived={result['success']}/{result['n']}, shortest={result['shortest']}")
