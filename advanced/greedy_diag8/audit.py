"""CPU replay of single-branch repair and the matching four-branch candidate pools."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent
ARMS = ("plain", "physical", "grammar", "both", "goal_eos")
METRICS = ("success", "feasible", "optimal")
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def payload(path):
    if path.exists():
        return path.read_bytes()
    return gzip.decompress(Path(str(path) + ".gz").read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(data):
    records = [json.loads(line) for line in data.splitlines() if line]
    result = {r["id"]: r for r in records}
    assert len(result) == len(records), "Duplicate question ID"
    return result


def shortest(world):
    start, goal = tuple(world["start"]), tuple(world["goal"])
    remaining = {(r, c) for r in range(6) for c in range(6)} - set(map(tuple, world["obstacles"]))
    assert start != goal and start in remaining and goal in remaining
    remaining.remove(start)
    queue = deque([(start, 0)])
    while queue:
        (r, c), distance = queue.popleft()
        if (r, c) == goal:
            return distance
        for dr, dc in MOVES.values():
            dest = (r + dr, c + dc)
            if dest in remaining:
                remaining.remove(dest)
                queue.append((dest, distance + 1))
    raise ValueError("Unreachable goal")


def replay(world, text, distance, stop):
    words = text.split()
    trace = [world["start"]]
    step = reason = attempted = None
    for step_number, action in enumerate(words, 1):
        if action not in MOVES:
            step, reason = step_number, "illegal_action"
            break
        dr, dc = MOVES[action]
        dest = [trace[-1][0] + dr, trace[-1][1] + dc]
        if min(dest) < 0 or max(dest) >= 6:
            step, reason, attempted = step_number, "boundary", dest
            break
        if dest in world["obstacles"]:
            step, reason, attempted = step_number, "obstacle", dest
            break
        trace.append(dest)
    if reason is None and trace[-1] != world["goal"]:
        step, reason = len(words) + 1, "wrong_goal"
    execution = dict(
        success=reason is None,
        feasible=reason in (None, "wrong_goal"),
        trajectory=trace,
        reason=reason,
        step=step,
        attempted=attempted,
    )
    parseable = bool(words) and all(word in MOVES for word in words)
    success = parseable and execution["success"]
    first_goal = trace.index(world["goal"]) if world["goal"] in trace else None
    grade = dict(
        success=success,
        feasible=parseable and execution["feasible"],
        optimal=success and len(words) == distance,
        actions=len(words),
        first_goal=first_goal,
        beyond_first_goal=first_goal is not None and first_goal < len(words),
        revisited=len(set(map(tuple, trace))) < len(trace),
        reason=("empty" if not words else reason or "success"),
        termination=stop,
    )
    return grade, execution


def check_one(arm, op, world, distance, reference_run):
    text, token_ids, stop = op["text"], op["token_ids"], op["termination"]
    eos = reference_run["eos_id"]
    assert token_ids[0] == reference_run["decoder_start_id"]
    assert 1 <= len(token_ids) - 1 <= 64 and eos not in token_ids[1:-1]
    assert (stop == "eos" and token_ids[-1] == eos) or (
        stop == "limit" and len(token_ids) == 65 and token_ids[-1] != eos
    )
    assert math.isfinite(op["seconds"]) and op["seconds"] >= 0
    grade, executed = replay(world, text, distance, stop)
    assert executed == op["execution"]
    if arm in ("grammar", "both", "goal_eos"):
        spellings = reference_run["action_encodings"]
        expected = []
        for i, word in enumerate(text.split()):
            expected.extend(spellings["initial" if i == 0 else "continuation"][word])
        assert token_ids[1:] == expected + ([eos] if stop == "eos" else [])
    if arm in ("both", "goal_eos", "physical"):
        assert executed["reason"] not in ("boundary", "obstacle")
    if arm == "goal_eos" and stop == "eos":
        assert grade["success"]
    return grade


def four_choices(op, world, distance):
    """Grade two submissions from one ranked pool: model top choice and first success."""
    pool = op["pool"]
    assert len(pool) == 4 and [c["rank"] for c in pool] == [1, 2, 3, 4]
    live = [c for c in pool if c["alive"]]
    assert live and [c["rank"] for c in live] == list(range(1, len(live) + 1))
    assert live == sorted(live, key=lambda c: (-c["sequence_score"], c["return_index"]))
    grades = []
    first_success_rank = None
    for candidate in live:
        grade, execution = replay(world, candidate["text"], distance, candidate["termination"])
        assert execution == candidate["execution"]
        grades.append(grade)
        if first_success_rank is None and grade["success"]:
            first_success_rank = candidate["rank"]
    selected_rank = first_success_rank or 1
    assert op["first_success"] == first_success_rank and op["selected"] == selected_rank
    return grades[0], grades[selected_rank - 1]


def question(source, emitted, saved, reference_run):
    """Align the draft, new single-branch answer and archived four-branch pool by question."""
    group, world = source["group"], source["world"]
    assert group == emitted["group"] == saved["group"]
    assert all(saved[key] == val for key, val in source.items())
    distance = shortest(world)
    assert distance == source["distance"]
    draft, execution = replay(world, source["draft"], distance, "kept")
    invalid = not draft["success"]
    expected_feedback = (
        "valid" if not invalid else f"invalid | step={execution['step']} | reason={execution['reason']}"
    )
    assert expected_feedback == source["feedback"] and invalid == (source["prompt"] is not None)
    assert set(emitted["arms"]) == (set(ARMS) if invalid else set())
    assert bool(saved["arms"]) == invalid
    results = {"draft": draft, "prior_greedy": draft}
    if invalid:
        results["prior_greedy"], _ = replay(world, source["greedy"], distance, "unrecorded")
    else:
        assert source["draft"] == source["greedy"]
    costs = {}
    plain_mismatch = None
    for arm in ARMS:
        if not invalid:
            # All three methods submit the successful draft and incur zero repair calls.
            for method in ("one_", "four_top_", "four_selected_"):
                results[method + arm] = draft
            continue
        single_run = emitted["arms"][arm]
        beam_run = saved["arms"][arm + "4"]
        results["one_" + arm] = check_one(arm, single_run, world, distance, reference_run)
        model_choice, executor_choice = four_choices(beam_run, world, distance)
        results["four_top_" + arm] = model_choice
        results["four_selected_" + arm] = executor_choice
        costs[arm] = dict(one_seconds=single_run["seconds"], four_seconds=beam_run["seconds"])
        if arm == "plain" and single_run["text"] != source["greedy"]:
            plain_mismatch = dict(one=single_run["text"], prior_greedy=source["greedy"])
    return dict(
        id=source["id"],
        group=group,
        difficulty=source["difficulty"],
        distance=distance,
        invalid=invalid,
        paired_id=source["paired_id"],
        reused_from=source["reused_from"],
        results=results,
        costs=costs,
        plain_mismatch=plain_mismatch,
    )


def contrast(items, before, after):
    changes = {}
    for metric in METRICS:
        gain, loss = [], []
        for row in items:
            first = row["results"][before][metric]
            last = row["results"][after][metric]
            if first != last:
                (gain if last else loss).append(row["id"])
        changes[metric] = dict(gain=gain, loss=loss)
    return changes


def summarize(items):
    totals, costs, comparisons = {}, {}, {}
    for label in items[0]["results"]:
        grades = [r["results"][label] for r in items]
        totals[label] = {m: sum(g[m] for g in grades) for m in METRICS}
        totals[label].update(
            termination=dict(Counter(g["termination"] for g in grades)),
            faults=dict(Counter(g["reason"] for g in grades)),
            revisited=sum(g["revisited"] for g in grades),
            beyond_first_goal=sum(g["beyond_first_goal"] for g in grades),
        )
    for arm in ARMS:
        one, top, selected = "one_" + arm, "four_top_" + arm, "four_selected_" + arm
        for before, after in ((one, top), (one, selected), (top, selected)):
            comparisons[before + "_to_" + after] = contrast(items, before, after)
        requests = [row["costs"][arm] for row in items if row["invalid"]]
        costs[arm] = dict(
            calls=len(requests),
            **{
                field: sum(request[field] for request in requests)
                for field in ("one_seconds", "four_seconds")
            },
        )
    for before, after in (
        ("plain", "physical"),
        ("plain", "grammar"),
        ("grammar", "both"),
        ("physical", "both"),
        ("both", "goal_eos"),
    ):
        key = "one_" + before + "_to_one_" + after
        comparisons[key] = contrast(items, "one_" + before, "one_" + after)
    return dict(
        n=len(items),
        invalid=sum(r["invalid"] for r in items),
        scores=totals,
        costs=costs,
        contrasts=comparisons,
    )


def audit(stage, ref, out):
    src = payload(ref / "inputs" / (stage + ".jsonl"))
    manifest = payload(ref / "inputs" / (stage + ".manifest.json"))
    four = payload(ref / "results" / (stage + ".pools.jsonl"))
    one = payload(out / (stage + ".jsonl"))
    reference_run = json.loads(payload(ref / "results" / (stage + ".runtime.json")))
    runtime = json.loads(payload(out / (stage + ".runtime.json")))
    definition, binding = json.loads(manifest), runtime["binding"]
    assert sha((HERE / "run.py").read_bytes()) == binding["code_sha256"]
    assert binding["reference_code"] == reference_run["binding"]["code"]
    assert definition["run_id"] == "abc-cross-v1-diag8" and definition["stage"] == stage
    assert definition["model"] == reference_run["model"] == binding["model"]
    assert binding["seed"] == definition["seed"] == 405106
    assert sha(src) == definition["datasets"][stage]["inputs_sha256"] == binding["inputs_sha256"]
    assert sha(manifest) == binding["manifest_sha256"] == reference_run["binding"]["manifest_sha256"]
    assert sha(four) == reference_run["output_hashes"][stage + ".pools.jsonl"]
    assert sha(one) == runtime["output_sha256"]
    assert binding["options"]["num_beams"] == binding["options"]["num_return_sequences"] == 1
    for field in ("do_sample", "max_new_tokens", "forced_eos_token_id", "repetition_penalty"):
        assert binding["options"][field] == reference_run["decode"][field]
    assert binding["arms"] == list(ARMS) and runtime["eos_id"] == reference_run["eos_id"]
    assert runtime["decoder_start_id"] == reference_run["decoder_start_id"]
    sources, single, previous = map(jsonl, (src, one, four))
    assert sources.keys() == single.keys() == previous.keys()
    by_group = defaultdict(list)
    for key, source in sources.items():
        row = question(source, single[key], previous[key], reference_run)
        by_group[row["group"]].append(row)
    expected = {"dev": 40} if stage == "dev" else {"generated": 40, "single": 128, "double": 128}
    assert {name: len(rows) for name, rows in by_group.items()} == expected
    if stage == "test":
        for name in ("single", "double"):
            assert sum(r["invalid"] for r in by_group[name]) == 96
        for r in by_group["double"]:
            parent = sources[r["paired_id"]]
            current = sources[r["id"]]
            assert parent["group"] == "single" and parent["world"] == current["world"]
            assert (parent["prompt"] is not None) == r["invalid"]
            if not r["invalid"]:
                assert r["reused_from"] == parent["id"] and current["draft"] == parent["draft"]
    groups = {}
    mismatches = {}
    for group, items in by_group.items():
        failed = [r for r in items if r["invalid"]]
        groups[group] = dict(all=summarize(items), failed=summarize(failed), items=items)
        mismatches.update({r["id"]: r["plain_mismatch"] for r in failed if r["plain_mismatch"]})
    return dict(
        schema_version=1,
        run_id=definition["run_id"],
        stage=stage,
        model=binding["model"],
        inputs_sha256=sha(src),
        four_sha256=sha(four),
        one_sha256=sha(one),
        manifest_sha256=sha(manifest),
        plain_mismatches=mismatches,
        groups=groups,
    )


def save(path, data):
    raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if path.exists():
        assert raw == path.read_bytes(), "Recomputed summary differs from previously saved audit"
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
    os.replace(temporary, path)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    start = time.process_time()
    result = audit(args.stage, args.reference, args.out)
    save(args.out / (args.stage + ".audit.json"), result)
    for group, data in result["groups"].items():
        subset = data["failed" if group in ("single", "double") else "all"]
        print(group, "n=", subset["n"], " repair calls per arm=", subset["invalid"])
        print(
            "arm       successful(single, four-top, four-selected)  single(feasible, optimal, EOS, limit)"
        )
        for arm in ARMS:
            scores = subset["scores"]
            single = scores["one_" + arm]
            wins = [scores[prefix + arm]["success"] for prefix in ("one_", "four_top_", "four_selected_")]
            stops = single["termination"]
            print(
                arm,
                *wins,
                single["feasible"],
                single["optimal"],
                stops.get("eos", 0),
                stops.get("limit", 0),
            )
    print(
        "Single plain vs prior greedy text mismatches:",
        len(result["plain_mismatches"]),
        list(result["plain_mismatches"]),
    )
    print("Audit CPU seconds:", round(time.process_time() - start, 3))


if __name__ == "__main__":
    main()
