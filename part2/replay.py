"""Independent CPU audit from archived strings. Uses only the Python standard library."""

import argparse
import ast
import hashlib
import math
import random
from datetime import datetime
import json
import re
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = "abc-cross-v1-diag8"
SEED = 405106
GROUPS = ("dev", "generated", "single", "double")
QUOTAS = {
    "train": {"generate": (600, 300, 300), "verify": (1120, 240, 240), "repair": (840, 180, 180)},
    "dev": {"generate": (16, 12, 12), "verify": (32, 24, 24), "repair": (32, 24, 24)},
    "test": {"generate": (16, 12, 12), "verify": (24, 20, 20), "repair": (24, 20, 20)},
}
MOVES = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}
BRANCHES = ("self", "symbolic")
METRICS = ("success", "feasible", "optimal")
DIAGNOSTICS = {"gen_diagnostic": ("generate", "generation_pair_id"), "diagnostic": ("verify", "pair_id")}
RAW_MAPS = (
    "1goals_unseen_6x6.json",
    "1_train_set_6x6.json",
    "1dev_set_6x6.json",
    "1_goals_test_seen_6x6.json",
)


def read(path):
    return json.loads(path.read_bytes())


def prediction_digest(records):
    # Clock readings vary between reproductions. Compare model outputs and final decisions by ID.
    raw = [
        [
            k,
            r["draft"],
            r["verifier"]["output"],
            *[[r[b]["feedback"], r[b]["decision"], r[b]["final"]] for b in BRANCHES],
        ]
        for k, r in sorted(records.items())
    ]
    return hashlib.sha256(json.dumps(raw, separators=(",", ":")).encode()).hexdigest()


def rows(path):
    values = [json.loads(s) for s in path.read_bytes().splitlines()]
    ids = [x["id"] for x in values]
    assert len(ids) == len(set(ids)), path
    return {x["id"]: x for x in values}


def walk(world, text, distance):
    route = text.split()
    trail = [world["start"]]
    obstacles = world["obstacles"]
    attempted = why = step = None
    for i, move in enumerate(route, 1):
        if move not in MOVES:
            why, step = "illegal_action", i
            break
        cell = [a + b for a, b in zip(trail[-1], MOVES[move])]
        if min(cell) < 0 or max(cell) >= 6 or cell in obstacles:
            why = "obstacle" if cell in obstacles else "boundary"
            step, attempted = i, cell
            break
        trail.append(cell)
    if why is None and trail[-1] != world["goal"]:
        why, step = "wrong_goal", len(route) + 1
    parseable = bool(route) and set(route) <= MOVES.keys()
    legal = why in (None, "wrong_goal")
    success = bool(parseable and why is None)
    return dict(
        actions=route,
        parseable=parseable,
        success=success,
        feasible=bool(parseable and legal),
        optimal=success and len(route) == distance,
        execution=dict(
            success=why is None,
            feasible=legal,
            step=step,
            reason=why,
            trajectory=trail,
            attempted=attempted,
        ),
    )


def bfs(world):
    start, goal = tuple(world["start"]), tuple(world["goal"])
    available = {(r, c) for r in range(6) for c in range(6)} - set(map(tuple, world["obstacles"]))
    frontier = deque([(start, 0)])
    available.remove(start)
    while frontier:
        cell, cost = frontier.popleft()
        if cell == goal:
            return cost
        for dx, dy in MOVES.values():
            nxt = (cell[0] + dx, cell[1] + dy)
            if nxt in available:
                frontier.append((nxt, cost + 1))
                available.remove(nxt)
    raise ValueError("goal unreachable")


def diagnosis(text):
    text = text.strip()
    if text == "valid":
        return "valid", None, None
    m = re.fullmatch(
        r"invalid\s*\|\s*step\s*=\s*([1-9]\d*)\s*\|\s*reason\s*=\s*(boundary|obstacle|wrong_goal|illegal_action)",
        text,
    )
    return ("invalid", int(m[1]), m[2]) if m else ("unparseable", None, None)


def repair_changes(records, branch):
    """Count what happened to each draft after one round of feedback."""
    outcomes = {
        (True, True): "kept",
        (False, True): "rescued",
        (True, False): "broken",
        (False, False): "failed",
    }
    counts = dict.fromkeys(
        (*outcomes.values(), "triggered", "same_text", "new_collision_cell", "changed_first_reason"), 0
    )
    for row in records:
        before = row["direct"]
        decision = row[branch]
        after = decision["score"]
        counts[outcomes[before["success"], after["success"]]] += 1
        if decision["decision"] == "repair":
            counts["triggered"] += 1
            counts["same_text"] += decision["final"] == row["draft"]

        original_error = before["execution"]
        final_error = after["execution"]
        if final_error["reason"] == "obstacle":
            counts["new_collision_cell"] += (
                original_error["reason"] != "obstacle"
                or original_error["attempted"] != final_error["attempted"]
            )
        if original_error["reason"] and final_error["reason"]:
            counts["changed_first_reason"] += original_error["reason"] != final_error["reason"]

    # Independently check all four outcomes by comparing the sets of successful IDs.
    before_ids = {row["id"] for row in records if row["direct"]["success"]}
    after_ids = {row["id"] for row in records if row[branch]["score"]["success"]}
    assert counts["kept"] == len(before_ids & after_ids)
    assert counts["rescued"] == len(after_ids - before_ids)
    assert counts["broken"] == len(before_ids - after_ids)
    assert counts["failed"] == len(records) - len(before_ids | after_ids)
    assert sum(counts[name] for name in outcomes.values()) == len(records)
    return counts


def verifier_counts(records):
    """Compare the model's diagnosis with the first error observed in the grid."""
    confusion = {
        truth: dict.fromkeys(("valid", "invalid", "unparseable"), 0) for truth in ("valid", "invalid")
    }
    fields = ("n", "flagged", "step", "reason", "joint", "self_success", "symbolic_success")
    by_reason = {}
    for row in records:
        truth = "valid" if row["direct"]["success"] else "invalid"
        execution = row["direct"]["execution"]
        prediction = row["self"]
        confusion[truth][prediction["label"]] += 1

        reason = execution["reason"] or "valid"
        if reason not in by_reason:
            by_reason[reason] = Counter(dict.fromkeys(fields, 0))
        counts = by_reason[reason]
        counts["n"] += 1
        if prediction["label"] == "invalid":
            counts["flagged"] += 1
            step_matches = prediction["step"] == execution["step"]
            reason_matches = prediction["reason"] == execution["reason"]
            counts["step"] += step_matches
            counts["reason"] += reason_matches
            counts["joint"] += step_matches and reason_matches
        for branch in BRANCHES:
            counts[branch + "_success"] += row[branch]["score"]["success"]
    return confusion, by_reason


def verifier_macro_f1(confusion):
    """Average F1 for valid and invalid. Unparseable predictions count as misses."""
    f1 = []
    for label in confusion:
        true_positives = confusion[label][label]
        actual = sum(confusion[label].values())
        predicted = sum(row[label] for row in confusion.values())
        denominator = actual + predicted
        f1.append(2 * true_positives / denominator if denominator else 0)
    return sum(f1) / len(f1)


def summary(records):
    """Report route quality, repair outcomes and verifier accuracy for this group."""
    scores = {}
    for method in ("direct", *BRANCHES):
        grades = [r["direct"] if method == "direct" else r[method]["score"] for r in records]
        scores[method] = {metric: sum(grade[metric] for grade in grades) for metric in METRICS}

    changes = {branch: repair_changes(records, branch) for branch in BRANCHES}
    for branch, counts in changes.items():
        assert counts["rescued"] + counts["kept"] == scores[branch]["success"]
        assert counts["kept"] + counts["broken"] == scores["direct"]["success"]

    confusion, failure_types = verifier_counts(records)
    return dict(
        n=len(records),
        scores=scores,
        changes=changes,
        confusion=confusion,
        macro_f1=verifier_macro_f1(confusion),
        failure_types=failure_types,
        new_model_calls=sum(row["new_model_calls"] for row in records),
    )


def inspect_outputs(r):
    world, draft = r["world"], r["draft"]
    validate_map(world, r["distance"], r["difficulty"], r["layout_id"])
    direct = walk(world, draft, r["distance"])
    assert direct == r["direct"]
    ex = direct["execution"]

    def coord(x):
        return f"({x[0]}, {x[1]})"

    map_text = (
        f"6 by 6 grid. Start {coord(world['start'])}. Goal {coord(world['goal'])}. Obstacles "
        + ", ".join(map(coord, world["obstacles"]))
        + "."
    )
    candidate = map_text + " Candidate: " + " ".join(draft.split()) + "."
    assert r["verifier"]["input"] == "verify: " + candidate
    assert r["self"]["feedback"] == r["verifier"]["output"]
    assert r["symbolic"]["feedback"] == (
        "valid" if ex["success"] else f"invalid | step={ex['step']} | reason={ex['reason']}"
    )
    original_prompts = {
        "generate": "generate: " + map_text,
        "verify": "verify: " + candidate,
        "repair": "repair: " + candidate + " Feedback: " + r["symbolic"]["feedback"] + ".",
    }
    assert r["input"] == original_prompts[r["source_task"]]
    for b in BRANCHES:
        branch = r[b]
        label, step, why = diagnosis(branch["feedback"])
        assert (label, step, why) == (branch["label"], branch["step"], branch["reason"])
        if label == "invalid":
            assert branch["decision"] == "repair" and branch["final"] == branch["repair"]["output"]
            assert (
                branch["repair"]["input"]
                == f"repair: {candidate} Feedback: invalid | step={step} | reason={why}."
            )
        else:
            assert (branch["decision"], branch["repair"], branch["final"]) == ("keep_" + label, None, draft)
        assert branch["score"] == walk(world, branch["final"], r["distance"])
    calls = 1 + sum(r[b]["decision"] == "repair" for b in BRANCHES)
    assert r["new_model_calls"] == (0 if r["reused_from"] else calls)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(row):
    world = row.get("world", row)
    return row["layout_id"], tuple(world["start"]), tuple(world["goal"])


def map_id(obstacles):
    signature = json.dumps([6, 6, sorted(obstacles)], separators=(",", ":")).encode()
    return hashlib.sha256(signature).hexdigest()[:20]


def abc(world, distance):
    """Derive A/B/C by stepping along both Manhattan orders, independently of P1 labels."""
    origin, goal = world["start"], world["goal"]
    dr, dc = goal[0] - origin[0], goal[1] - origin[1]
    vertical = ["up" if dr < 0 else "down"] * abs(dr)
    horizontal = ["left" if dc < 0 else "right"] * abs(dc)
    fixed_ok = any(
        walk(world, " ".join(route), distance)["success"]
        for route in [vertical + horizontal, horizontal + vertical]
    )
    return "A" if fixed_ok else "B" if distance == abs(dr) + abs(dc) else "C"


def validate_map(world, distance, difficulty, layout_id):
    origin, goal = world["start"], world["goal"]
    walls = set(map(tuple, world["obstacles"]))
    assert tuple(origin) not in walls and tuple(goal) not in walls and origin != goal
    assert all(
        len(p) == 2 and all(isinstance(v, int) and 0 <= v < 6 for v in p)
        for p in [origin, goal, *world["obstacles"]]
    )
    assert len(walls) == len(world["obstacles"]) and layout_id == map_id(walls)
    assert distance == bfs(world)
    assert difficulty == abc(world, distance), (world, difficulty)


def paired_candidates(datasets):
    singles = datasets["single"]
    pairs = list(datasets["double"].values())
    paired_ids = [r["paired_id"] for r in pairs]
    assert len(paired_ids) == len(set(paired_ids)) and set(paired_ids) == set(singles)
    for r in pairs:
        prior = singles[r["paired_id"]]
        assert all(
            r[k] == prior[k] for k in ("world", "distance", "difficulty", "layout_id", "source_task")
        )
        if prior["direct"]["success"]:
            assert r["reused_from"] == prior["id"] and not r["edits"] and not prior["edits"]
            assert all(r[k] == prior[k] for k in ("draft", "direct", "verifier", "self", "symbolic"))
        else:
            assert r["reused_from"] is None and r["draft"] != prior["draft"]
            assert not r["direct"]["success"] and len(r["edits"]) == 2 and len(prior["edits"]) == 1
            checks = r["single_checks"]
            assert len(checks) == 2 and [s["edit"] for s in checks] == r["edits"]
            for check in checks:
                execution = walk(r["world"], " ".join(check["candidate"]), r["distance"])["execution"]
                assert execution == check["execution"] and not execution["success"]
    assert sum(bool(r["reused_from"]) for r in pairs) == 32
    for group in ("single", "double"):
        assert sum(r["direct"]["success"] for r in datasets[group].values()) == 32


def select_cases(datasets):
    """Lexicographically first ID within each behavior; zero occurrences do not select a case."""
    representatives, counts = {}, {}

    def select(group, key, predicate):
        hits = sorted(k for k, r in datasets[group].items() if predicate(r))
        counts[key] = len(hits)
        if hits:
            representatives[key] = hits[0]

    def ex(r):
        return r["direct"]["execution"]

    def outcome(r, branch):
        return r[branch]["score"]["execution"]

    def partial(r):
        singles = {tuple(s["candidate"]) for s in (r.get("single_checks") or [])}
        return bool(singles) and any(
            r[b]["decision"] == "repair"
            and not r[b]["score"]["success"]
            and tuple(r[b]["final"].split()) in singles
            for b in BRANCHES
        )

    select("generated", "missed", lambda r: not r["direct"]["success"] and r["self"]["label"] == "valid")
    select(
        "generated",
        "mislocated",
        lambda r: not r["direct"]["success"]
        and r["self"]["label"] == "invalid"
        and r["self"]["step"] != ex(r)["step"],
    )
    select("generated", "false_alarm", lambda r: r["direct"]["success"] and r["self"]["label"] == "invalid")
    select(
        "generated",
        "rescued_end",
        lambda r: ex(r)["reason"] == "wrong_goal" and r["symbolic"]["score"]["success"],
    )
    select(
        "generated",
        "rescued_hit",
        lambda r: ex(r)["reason"] == "obstacle" and r["symbolic"]["score"]["success"],
    )
    select(
        "generated",
        "any_rescue",
        lambda r: not r["direct"]["success"] and any(r[b]["score"]["success"] for b in BRANCHES),
    )
    select(
        "generated", "self_rescue", lambda r: not r["direct"]["success"] and r["self"]["score"]["success"]
    )
    select(
        "generated", "self_broke", lambda r: r["direct"]["success"] and not r["self"]["score"]["success"]
    )
    select(
        "generated",
        "new_hit",
        lambda r: any(
            outcome(r, b)["reason"] == "obstacle"
            and (ex(r)["reason"], ex(r)["attempted"]) != ("obstacle", outcome(r, b)["attempted"])
            for b in BRANCHES
        ),
    )
    select(
        "generated",
        "correct_but_failed",
        lambda r: not r["direct"]["success"]
        and diagnosis(r["self"]["feedback"]) == diagnosis(r["symbolic"]["feedback"])
        and not r["self"]["score"]["success"],
    )
    select(
        "generated",
        "diagnosed",
        lambda r: ex(r)["reason"] == "obstacle"
        and diagnosis(r["self"]["feedback"]) == diagnosis(r["symbolic"]["feedback"])
        and outcome(r, "self")["reason"] == "wrong_goal",
    )
    select(
        "generated",
        "still_failed",
        lambda r: not r["direct"]["success"] and all(not r[b]["score"]["success"] for b in BRANCHES),
    )
    select("generated", "detour", lambda r: r["direct"]["success"] and not r["direct"]["optimal"])
    select(
        "single", "broken_control", lambda r: r["direct"]["success"] and not r["self"]["score"]["success"]
    )
    select("double", "partial", partial)
    return representatives, counts


def cause_counts(records):
    """Partition these counts by true initial state, trigger decision, and final outcome."""
    result = {}
    for branch in BRANCHES:
        table = {}
        for r in records:
            initial = "valid" if r["direct"]["success"] else "invalid"
            decision = r[branch]["decision"]
            end = "success" if r[branch]["score"]["success"] else "failed"
            bucket = table.setdefault(initial, {}).setdefault(
                decision, {"success": 0, "failed": 0, "unchanged_text": 0}
            )
            bucket[end] += 1
            bucket["unchanged_text"] += r[branch]["final"] == r["draft"]
        assert sum(
            cell["success"] + cell["failed"] for row in table.values() for cell in row.values()
        ) == len(records)
        result[branch] = table
    return result


def quota_table(records, task_key):
    counts = Counter((r[task_key], r["difficulty"]) for r in records)
    assert all(t in QUOTAS["test"] and d in "ABC" for t, d in counts)
    return {task: {d: counts[task, d] for d in "ABC"} for task in QUOTAS["test"]}


def expected_quota(split):
    return {task: dict(zip("ABC", n)) for task, n in QUOTAS[split].items()}


def audit_cost(records, measured):
    fresh = [r for r in records if r["reused_from"] is None]
    counts = dict(
        rows=len(records),
        reused=len(records) - len(fresh),
        verify=len(fresh),
        self_repair=sum(r["self"]["decision"] == "repair" for r in fresh),
        symbolic_repair=sum(r["symbolic"]["decision"] == "repair" for r in fresh),
    )
    assert all(measured[k] == v for k, v in counts.items()), (measured, counts)
    seconds = Counter(verify=0.0, self_repair=0.0, symbolic_repair=0.0)
    for r in fresh:
        calls = [("verify", r["verifier"])] + [
            (b + "_repair", r[b]["repair"]) for b in BRANCHES if r[b]["repair"]
        ]
        for name, call in calls:
            assert call["input_tokens"] > 0 and call["seconds"] >= 0 and math.isfinite(call["seconds"])
            seconds[name] += call["seconds"]
    assert math.isclose(
        sum(seconds.values()), measured["synchronized_decode_seconds"], rel_tol=1e-8, abs_tol=1e-7
    )
    assert (
        sum(r["new_model_calls"] for r in records)
        == counts["verify"] + counts["self_repair"] + counts["symbolic_repair"]
    )
    return dict(counts=counts, seconds_by_call=dict(seconds))


def verify_lock(out, baseline):
    assert baseline["run_tag"] == TAG and baseline["seed"] == SEED
    p1_sha = baseline["p1_ready_sha256"]
    assert re.fullmatch(r"[a-f0-9]{64}", p1_sha)
    lock, dev, test = [
        read(out / name) for name in ("protocol_lock.json", "dev_runtime.json", "test_runtime.json")
    ]
    assert all(doc["run_tag"] == TAG and doc["p1_ready_sha256"] == p1_sha for doc in (lock, dev, test))
    for path, field in [
        (HERE / "run.py", "run_sha256"),
        (HERE / "baseline.json", "baseline_sha256"),
        (out / "dev.jsonl", "dev_result_sha256"),
        (out / "dev_runtime.json", "dev_runtime_sha256"),
    ]:
        assert sha(path) == lock[field], path
    expected_hashes = {k: lock[k] for k in ("run_sha256", "baseline_sha256", "p1_ready_sha256")}
    for stage, runtime, groups in [
        ("dev", dev, ("dev",)),
        ("test", test, ("generated", "single", "double")),
    ]:
        assert runtime["hashes"] == expected_hashes
        signature = dict(stage=stage, run_tag=TAG, **expected_hashes)
        if stage == "test":
            signature["protocol_lock_sha256"] = sha(out / "protocol_lock.json")
        assert runtime["signature"] == signature
        assert runtime["selected"] == baseline["selected"]
        assert runtime["artifact_sha256"] == {g + ".jsonl": sha(out / (g + ".jsonl")) for g in groups}
        assert runtime["seconds"] > 0 and runtime["peak_allocated_MiB"] > 0
        assert runtime["peak_reserved_MiB"] >= runtime["peak_allocated_MiB"]
        sessions = runtime["sessions"]
        assert sessions and sessions[-1]["status"] == "complete"
        assert runtime["started_utc"] == sessions[0]["started_utc"]
        assert math.isclose(sum(s["seconds"] for s in sessions), runtime["seconds"])
        assert runtime["partial_session_time_lower_bound"] == any(
            s["status"] == "interrupted_after_last_checkpoint" for s in sessions
        )
        starts = sum(s["calls_started"] for s in sessions)
        completions = sum(s["calls_completed"] for s in sessions)
        unique = sum(
            c[k] for c in runtime["counts"].values() for k in ("verify", "self_repair", "symbolic_repair")
        )
        assert starts >= completions and starts >= unique
        if len(sessions) == 1:
            assert starts == completions == unique
    parse = datetime.fromisoformat
    assert parse(dev["started_utc"]) <= parse(dev["finished_utc"]) <= parse(lock["locked_utc"])
    assert parse(lock["locked_utc"]) <= parse(test["started_utc"]) <= parse(test["finished_utc"])
    (rule_node,) = [
        node
        for node in ast.parse((HERE / "run.py").read_bytes()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(v, ast.Name) and v.id == "RULES" for v in node.targets)
    ]
    assert lock["rules"] == ast.literal_eval(rule_node.value)
    assert lock["seed"] == baseline["seed"] and lock["selected"] == baseline["selected"]
    return lock, dev, test


def verify_baseline(baseline):
    p1 = HERE / baseline["p1_snapshot"]
    assert sha(p1) == baseline["p1_ready_sha256"]
    ready = read(p1)
    selected, files, hashes = baseline["selected"], baseline["files"], baseline["hashes"]
    assert ready["run_tag"] == TAG and ready["seed"] == SEED and ready["inference_ready"] is True
    assert (ready["primary"], ready["best_epoch"]) == (selected["key"], selected["epoch"])
    assert hashes[files["checkpoint"]] == selected["checkpoint_sha256"]
    assert hashes[files["dev_predictions"]] == selected["dev_predictions_sha256"]
    assert ready["primary_regular"]["generate"] == baseline["direct"]
    for role in files:
        relative = files[role]
        item = ready["artifacts"][relative]
        expected = item["sha256"] if isinstance(item, dict) else item
        assert hashes[relative] == expected, role


def verify_ordinary_drafts(datasets, baseline, runtimes):
    for split, group in (("dev", "dev"), ("test", "generated")):
        records = datasets[group]
        proof = baseline["regular_generation"][split]
        assert list(records) == proof["ids"] and len(records) == proof["count"] == 40
        assert (
            Counter(r["difficulty"] for r in records.values())
            == proof["by_difficulty"]
            == {"A": 16, "B": 12, "C": 12}
        )
        assert runtimes[split]["regular_generation_ids"] == proof["ids"]
        # Reconstruct the two-field JSONL emitted by the P1 handoff, including its encoding.
        original = "".join(
            json.dumps({"id": k, "prediction": r["draft"]}, ensure_ascii=False) + "\n"
            for k, r in records.items()
        )
        digest = hashlib.sha256(original.encode()).hexdigest()
        assert digest == proof["sha256"] == runtimes[split]["generation_only_sha256"]
        assert digest == baseline["hashes"][baseline["files"][split + "_generation_only"]]


def published_results(out, baseline):
    verify_baseline(baseline)
    lock, dev, test = verify_lock(out, baseline)
    datasets = {group: rows(out / (group + ".jsonl")) for group in GROUPS}
    sizes = {group: len(datasets[group]) for group in GROUPS}
    assert sizes == {"dev": 40, "generated": 40, "single": 128, "double": 128}
    assert len(set.union(*(set(records) for records in datasets.values()))) == sum(sizes.values())
    verify_ordinary_drafts(datasets, baseline, {"dev": dev, "test": test})
    paired_candidates(datasets)
    dev_decisions = Counter(r["self"]["decision"] for r in datasets["dev"].values())
    assert dev_decisions == lock["dev_self_decisions"]
    costs, groups, strata, causes = {}, {}, {}, {}
    for group, records in datasets.items():
        items = list(records.values())
        runtime = dev if group == "dev" else test
        generated = group in ("dev", "generated")
        for r in items:
            assert r["run_tag"] == TAG
            assert (r["source_task"] == "generate") == generated
            if group != "double":
                assert r["paired_id"] is None and r["reused_from"] is None
            inspect_outputs(r)
        costs[group] = audit_cost(items, runtime["counts"][group])
        groups[group] = summary(items)
        strata[group] = {
            difficulty: summary([r for r in items if r["difficulty"] == difficulty]) for difficulty in "ABC"
        }
        causes[group] = cause_counts(items)

    dev_quotas = quota_table(datasets["dev"].values(), "source_task")
    assert dev_quotas["generate"] == expected_quota("dev")["generate"]
    test_quotas = quota_table(
        [*datasets["generated"].values(), *datasets["single"].values()], "source_task"
    )
    assert test_quotas == expected_quota("test")
    for metric in METRICS:
        n = groups["generated"]["scores"]["direct"][metric]
        den = groups["generated"]["n"]
        expected = baseline["direct"][metric]
        assert (n, den) == (expected["n"], expected["total"]) and math.isclose(n / den, expected["rate"]), (
            metric
        )
    dev_layouts = {r["layout_id"] for r in datasets["dev"].values()}
    test_layouts = {r["layout_id"] for g in ("generated", "single") for r in datasets[g].values()}
    assert dev_layouts.isdisjoint(test_layouts)
    reps, case_counts = select_cases(datasets)
    paired = {}
    for b in BRANCHES:
        pairs = Counter(
            (datasets["single"][r["paired_id"]][b]["score"]["success"], r[b]["score"]["success"])
            for r in datasets["double"].values()
            if not r["reused_from"]
        )
        paired[b] = dict(
            both=pairs[True, True],
            single_only=pairs[True, False],
            double_only=pairs[False, True],
            neither=pairs[False, False],
        )
        assert sum(paired[b].values()) == 96
    result = dict(
        run_tag=TAG,
        seed=SEED,
        p1_ready_sha256=baseline["p1_ready_sha256"],
        model_key=baseline["selected"]["key"],
        epoch=baseline["selected"]["epoch"],
        groups=groups,
        by_difficulty=strata,
        cause_by_branch=causes,
        paired_repairs=paired,
        costs=costs,
        representative_ids=reps,
        case_counts=case_counts,
        replayed_rows=sum(sizes.values()),
        replayed_final_routes=3 * sum(sizes.values()),
        hashes={g + ".jsonl": sha(out / (g + ".jsonl")) for g in GROUPS},
        auxiliary_hashes={
            n: sha(out / n) for n in ("protocol_lock.json", "test_runtime.json", "dev_runtime.json")
        },
        prediction_digests={g: prediction_digest(rs) for g, rs in datasets.items()},
    )
    return datasets, result


def diagnostic_pairs(role, data):
    task, pair_field = DIAGNOSTICS[role]
    grouped = defaultdict(list)
    for row in data:
        assert row["split"] == role and row["task"] == task
        validate_map(row, row["distance"], row["difficulty"], row["layout_id"])
        ref = walk(row, " ".join(row["reference"]), row["distance"])
        assert ref["optimal"]
        grouped[row[pair_field]].append(row)
    assert len(grouped) == 8 and len(data) == 16
    pair_rows, details = {}, {}
    for pair, members in grouped.items():
        a, b = members
        assert (a["start"], a["goal"]) == (b["start"], b["goal"]) and a["layout_id"] != b["layout_id"]
        pair_rows[pair] = [r["id"] for r in members]
        if role == "gen_diagnostic":
            legal = [[m for m in MOVES if walk(r, m, r["distance"])["feasible"]] for r in members]
            assert all(
                first and set(first) == set(r["legal_first_steps"]) for first, r in zip(legal, members)
            )
            assert set(legal[0]).isdisjoint(legal[1])
            details[pair] = dict(legal_first_steps=legal)
        else:
            assert a["candidate"] == b["candidate"]
            executions = {
                r["id"]: walk(r, " ".join(r["candidate"]), r["distance"])["execution"] for r in members
            }
            assert all(r["execution"] == executions[r["id"]] for r in members)
            (valid,) = [r for r in members if executions[r["id"]]["success"]]
            (changed,) = [r for r in members if executions[r["id"]]["reason"] == "obstacle"]
            old_walls, new_walls = [set(map(tuple, r["obstacles"])) for r in (valid, changed)]
            (removed,) = old_walls - new_walls
            (added,) = new_walls - old_walls
            collision = executions[changed["id"]]
            assert changed["moved_obstacle"] == dict(old=list(removed), new=list(added))
            assert collision["attempted"] == list(added)
            details[pair] = dict(
                valid_id=valid["id"],
                collision_id=changed["id"],
                removed=list(removed),
                added=list(added),
                first_collision_step=collision["step"],
            )
    return pair_rows, details


def excluded_diagnostics(raw, baseline, datasets):
    """Audit frozen P1 diagnostic *inputs*. No model predictions or P2 repair calls are used."""
    scopes = dict(
        development_generation=list(datasets["dev"].values()),
        regular_test=[*datasets["generated"].values(), *datasets["single"].values()],
        controlled_double=list(datasets["double"].values()),
    )
    regular = scopes["regular_test"]
    assert len(regular) == len({identity(r) for r in regular}) == len({r["id"] for r in regular}) == 168
    result = dict(
        owner="Part 1",
        p2_model_calls=0,
        included_in_p2_denominators=False,
        regular_test_rows=len(regular),
        p1_metrics="part1/results/final_summary.json",
        groups={},
    )
    for role in DIAGNOSTICS:
        relative = baseline["files"][role]
        original = raw[role]
        digest = hashlib.sha256(original.encode("utf-8")).hexdigest()
        assert digest == baseline["hashes"][relative]
        data = [json.loads(line) for line in original.splitlines()]
        pair_rows, details = diagnostic_pairs(role, data)
        ids = [r["id"] for r in data]
        proof = dict(ids=ids, count=len(ids), pairs=pair_rows, pair_count=len(pair_rows), sha256=digest)
        assert all(baseline["excluded_diagnostics"][role][k] == v for k, v in proof.items())
        templates = {identity(r) for r in data}
        layouts = {r["layout_id"] for r in data}
        assert len(templates) == len(set(ids)) == 16
        overlaps = {}
        for label, other in scopes.items():
            assert set(ids).isdisjoint(r["id"] for r in other), (role, label)
            assert templates.isdisjoint(identity(r) for r in other), (role, label)
            overlaps[label] = dict(
                other_rows=len(other),
                shared_ids=0,
                shared_map_endpoints=0,
                shared_layouts=len(layouts & {r["layout_id"] for r in other}),
            )
        scopes[role] = data
        # Preserve these two tiny source files byte-for-byte, so a standalone public bundle can
        # validate the signed P1 digests and repeat all map and pair checks without a P1 download.
        result["groups"][role] = dict(
            **proof,
            source=relative,
            distinct_layouts=len(layouts),
            overlaps=overlaps,
            pair_checks=details,
            source_jsonl=original,
        )
    result["formal_test_map_endpoints"] = len(regular) + sum(
        result["groups"][s]["count"] for s in DIAGNOSTICS
    )
    assert result["formal_test_map_endpoints"] == 200
    return result


def apply_edits(base, edits):
    # Offsets refer to the unedited route. Walk original indices once to avoid shifting them.
    by_offset = {e["offset"]: e for e in edits}
    assert len(by_offset) == len(edits)
    updated = []
    for i in range(len(base) + 1):
        edit = by_offset.get(i)
        if edit:
            op = edit["op"]
            if op == "truncate":
                break
            if op == "insert":
                updated.append(edit["value"])
            elif op == "replace":
                updated.append(edit["value"])
                continue
            elif op == "delete":
                continue
            else:
                raise ValueError(f"Unknown edit operation {op}")
        if i < len(base):
            updated.append(base[i])
    return updated


def identity_digest(identities):
    return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()


def redraw_ordinary(root, manifest, originals):
    # Rebuild the ordered raw pool. Keep source order through deduplication, as RNG.sample
    # samples positions. Pair membership and legal first steps never enter the draw.
    raw_hashes, inventory, heldout = {}, {}, set()
    for name in RAW_MAPS:
        path = root / "raw" / name
        raw_hashes[name] = sha(path)
        assert raw_hashes[name] == manifest["source_sha256"][name]
        for item in read(path):
            world = dict(start=item["start"], goal=item["goals"][0], obstacles=item["obstacles"])
            layout = map_id(world["obstacles"])
            if name == RAW_MAPS[0]:
                heldout.add(layout)
            key = layout, tuple(world["start"]), tuple(world["goal"])
            if key in inventory or world["start"] == world["goal"]:
                continue
            try:
                distance = bfs(world)
            except ValueError as exc:
                if str(exc) != "goal unreachable":
                    raise
                continue
            inventory[key] = abc(world, distance)
    remaining = sorted({key[0] for key in inventory} - heldout)
    random.Random(SEED).shuffle(remaining)
    dev_layouts = set(remaining[: max(1, round(len(remaining) * 0.15))])
    groups = {}
    for split, allowed in (("dev", dev_layouts), ("test", heldout)):
        if split not in originals:
            continue
        source = list(originals[split].values())
        blocked = {identity(r) for r in source if r["task"] != "generate"}
        picked = [r for r in source if r["task"] == "generate"]
        assert all("generation_pair_id" not in r for r in picked)
        assert len(picked) == 40
        strata = {}
        for label, n in expected_quota(split)["generate"].items():
            options = [
                k for k, d in inventory.items() if k[0] in allowed and k not in blocked and d == label
            ]
            salt = f"{TAG}:{SEED}:{split}:ordinary:{label}"
            selected = random.Random(salt).sample(options, n)
            actual = [identity(r) for r in picked if r["difficulty"] == label]
            assert selected == actual, (split, label, "ordinary draw differs")
            strata[label] = dict(
                seed=salt,
                candidate_count=len(options),
                candidate_order_sha256=identity_digest(options),
                n=n,
                selected_map_endpoints_sha256=identity_digest(actual),
            )
        groups[split] = dict(
            by_difficulty=strata,
            excluded_non_generation_templates=len(blocked),
            selected_map_endpoints_sha256=identity_digest([identity(r) for r in picked]),
        )
    return dict(
        raw_sha256=raw_hashes,
        splits=groups,
        method="Stratified random draw from reachable unused map/endpoints",
    )


def verify_sampling_summary(sampling, datasets, baseline):
    ready = read(HERE / baseline["p1_snapshot"])
    for name in RAW_MAPS:
        assert ready["artifacts"]["raw/" + name]["sha256"] == sampling["raw_sha256"][name]
    for split, group in (("dev", "dev"), ("test", "generated")):
        items = list(datasets[group].values())
        entry = sampling["splits"][split]
        assert entry["selected_map_endpoints_sha256"] == identity_digest([identity(r) for r in items])
        assert entry["excluded_non_generation_templates"] == sum(
            sum(v) for k, v in QUOTAS[split].items() if k != "generate"
        )
        for label, n in expected_quota(split)["generate"].items():
            detail = entry["by_difficulty"][label]
            observed = [identity(r) for r in items if r["difficulty"] == label]
            assert detail["n"] == len(observed) == n and detail["candidate_count"] >= n
            assert detail["selected_map_endpoints_sha256"] == identity_digest(observed)
            assert detail["seed"] == f"{TAG}:{SEED}:{split}:ordinary:{label}"
            assert re.fullmatch(r"[a-f0-9]{64}", detail["candidate_order_sha256"])


def archive_checks(root, baseline, datasets):
    files, hashes = baseline["files"], baseline["hashes"]
    for relative, expected in hashes.items():
        path = (root / relative).resolve()
        assert root in path.parents
        if relative == files["checkpoint"] and not path.is_file():
            # The light archive can reproduce all scores without a local GPU weight.
            continue
        assert sha(path) == expected, relative
    manifest = read(root / files["manifest"])
    assert manifest["seed"] == SEED and manifest["protocol"] == TAG
    for split in ("train", "dev", "test", "ood", *DIAGNOSTICS):
        assert manifest["sha256"][split] == hashes[files[split]]
    selection = read(root / files["selection"])
    chosen = baseline["selected"]
    assert (
        selection["primary"] == chosen["key"] and selection["best_epochs"][chosen["key"]] == chosen["epoch"]
    )
    assert chosen in selection["models"]
    metrics = read(root / files["metrics"])
    if "models" in metrics:
        assert metrics["primary"] == chosen["key"]
        metrics = metrics["models"][chosen["key"]]["test"]
    assert all(metrics["generate"][m] == baseline["direct"][m] for m in METRICS)

    originals = {split: rows(root / files[split]) for split in ("train", "dev", "test", "ood")}
    source_quotas = {}
    layouts = []
    for split in ("train", "dev", "test"):
        items = list(originals[split].values())
        assert {r["split"] for r in items} == {split}
        source_quotas[split] = quota_table(items, "task")
        assert source_quotas[split] == expected_quota(split), split
        for s in items:
            validate_map(s, s["distance"], s["difficulty"], s["layout_id"])
        layouts.append({s["layout_id"] for s in items})
    assert all(not a & b for i, a in enumerate(layouts) for b in layouts[i + 1 :])
    for group, split in [("dev", "dev"), ("generated", "test"), ("single", "test"), ("double", "ood")]:
        generated = group in ("dev", "generated")
        originals_for_group = {
            k: s for k, s in originals[split].items() if (s["task"] == "generate") == generated
        }
        records = datasets[group]
        assert list(originals_for_group) == list(records), group
        if generated:
            predictions = rows(root / files[split + "_predictions"])
            assert predictions.keys() == originals[split].keys()
            frozen = rows(root / files[split + "_generation_only"])
            assert frozen.keys() == records.keys()
            assert all(frozen[k]["prediction"] == predictions[k]["prediction"] for k in records)
        for k, r in records.items():
            src = originals_for_group[k]
            assert {a: src[a] for a in ("start", "goal", "obstacles")} == r["world"]
            assert (r["input"], r["difficulty"], r["layout_id"], r["distance"], r["source_task"]) == (
                src["input"],
                src["difficulty"],
                src["layout_id"],
                src["distance"],
                src["task"],
            )
            if generated:
                assert r["draft"] == predictions[k]["prediction"] and r["edits"] == src.get("edits")
            else:
                assert (
                    r["draft"] == " ".join(src["candidate"])
                    and src["execution"] == r["direct"]["execution"]
                )
                assert (
                    src["edits"] == r["edits"]
                    and apply_edits(src["base_route"], src["edits"]) == src["candidate"]
                )
                assert walk(r["world"], " ".join(src["base_route"]), src["distance"])["success"]
                if group == "double":
                    assert r["paired_id"] == src["paired_id"]
                    assert originals["test"][src["paired_id"]]["base_route"] == src["base_route"]
                    if src["edits"]:
                        assert src["single_checks"] == r["single_checks"]
                        for check in src["single_checks"]:
                            assert apply_edits(src["base_route"], [check["edit"]]) == check["candidate"]
    raw = {role: (root / files[role]).read_bytes().decode("utf-8") for role in DIAGNOSTICS}
    external = excluded_diagnostics(raw, baseline, datasets)
    sampling = redraw_ordinary(root, manifest, originals)
    return dict(source_quotas=source_quotas, p1_diagnostic=external, ordinary_sampling=sampling)


def audit(out, archive=None):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    started = time.process_time()
    baseline = read(HERE / "baseline.json")
    datasets, result = published_results(out, baseline)
    path = out / "replay.json"
    if archive is not None:
        root = Path(archive).resolve()
        result.update(archive_checks(root, baseline, datasets))
        verify_sampling_summary(result["ordinary_sampling"], datasets, baseline)
        result["checkpoint_bytes_checked_here"] = (root / baseline["files"]["checkpoint"]).is_file()
        result["cpu_seconds"] = time.process_time() - started
        temp = path.with_suffix(".json.tmp")
        temp.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
        temp.replace(path)
    else:
        saved = read(path)
        raw = {role: saved["p1_diagnostic"]["groups"][role]["source_jsonl"] for role in DIAGNOSTICS}
        result["p1_diagnostic"] = excluded_diagnostics(raw, baseline, datasets)
        verify_sampling_summary(saved["ordinary_sampling"], datasets, baseline)
        for key, value in result.items():
            assert saved[key] == value, f"Released replay summary mismatch in {key}"
        assert saved["source_quotas"] == {s: expected_quota(s) for s in QUOTAS}
        result = saved
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--archive", type=Path, help="Verify against P1 inputs and atomically write replay.json")
    args = p.parse_args()
    result = audit(args.out, args.archive)
    print(
        "Verified",
        result["run_tag"],
        result["replayed_rows"],
        "rows and",
        result["replayed_final_routes"],
        "route scores.",
    )
