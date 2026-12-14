"""Reproduce the candidate, map-intervention and paired scores using Python's standard library."""

import argparse
from collections import Counter, deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time


HERE = Path(__file__).resolve().parent
RUN = "abc-cross-v1-diag8"
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ARMS = ("plain4", "physical4", "plain16", "physical16", "grammar4", "both4", "goal_eos4")
METRICS = ("success", "feasible", "optimal")
CONTRASTS = (
    ("plain4", "physical4"),
    ("plain16", "physical16"),
    ("plain4", "plain16"),
    ("physical4", "physical16"),
    ("plain4", "grammar4"),
    ("physical4", "both4"),
    ("grammar4", "both4"),
    ("both4", "goal_eos4"),
    ("greedy", "plain4"),
)


def payload(path):
    """Hashes and comparisons use uncompressed bytes, so a gzip-only evidence bundle suffices."""
    if path.exists():
        return path.read_bytes()
    with gzip.open(str(path) + ".gz", "rb") as f:
        return f.read()


def read(path):
    return json.loads(payload(path))


def rows(path):
    return [json.loads(s) for s in payload(path).splitlines() if s]


def save(path, data):
    if path.exists() or Path(str(path) + ".gz").exists():
        assert read(path) == data, path
        return
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    temp.replace(path)


def digest(path):
    return hashlib.sha256(payload(path)).hexdigest()


def distance(world):
    start, goal = tuple(world["start"]), tuple(world["goal"])
    open_cells = {(r, c) for r in range(6) for c in range(6)} - set(map(tuple, world["obstacles"]))
    assert start in open_cells and goal in open_cells and start != goal
    todo = deque([(start, 0)])
    open_cells.remove(start)
    while todo:
        p, n = todo.popleft()
        if p == goal:
            return n
        for dr, dc in MOVES.values():
            q = p[0] + dr, p[1] + dc
            if q in open_cells:
                open_cells.remove(q)
                todo.append((q, n + 1))
    return None


def walk(world, text, dist):
    words = text.split()
    trail = [world["start"]]
    step = fault = attempted = None
    for i, word in enumerate(words, 1):
        if word not in MOVES:
            step, fault = i, "illegal_action"
            break
        dr, dc = MOVES[word]
        r, c = trail[-1]
        nxt = [r + dr, c + dc]
        if min(nxt) < 0 or max(nxt) >= 6:
            step, fault, attempted = i, "boundary", nxt
            break
        if nxt in world["obstacles"]:
            step, fault, attempted = i, "obstacle", nxt
            break
        trail.append(nxt)
    if fault is None and trail[-1] != world["goal"]:
        step, fault = len(words) + 1, "wrong_goal"
    legal = fault in (None, "wrong_goal")
    syntax = bool(words) and all(w in MOVES for w in words)
    success = syntax and fault is None
    execution = dict(
        success=fault is None,
        feasible=legal,
        step=step,
        reason=fault,
        trajectory=trail,
        attempted=attempted,
    )
    return dict(
        actions=words,
        parseable=syntax,
        feasible=syntax and legal,
        success=success,
        optimal=success and len(words) == dist,
        execution=execution,
    )


def difficulty(world, dist):
    r, c = world["start"]
    y, x = world["goal"]
    dy, dx = y - r, x - c
    v = ["down" if dy > 0 else "up"] * abs(dy)
    h = ["right" if dx > 0 else "left"] * abs(dx)
    if any(walk(world, " ".join(plan), dist)["success"] for plan in (h + v, v + h)):
        return "A"
    return "B" if len(h + v) == dist else "C"


def why(grade):
    if not grade["actions"]:
        return "empty"
    return grade["execution"]["reason"] or "success"


def repeat_cell(grade):
    trail = grade["execution"]["trajectory"]
    return len(set(map(tuple, trail))) < len(trail)


def diagnosis(grade):
    ex = grade["execution"]
    return "valid" if ex["success"] else f"invalid | step={ex['step']} | reason={ex['reason']}"


def prompt(world, draft, feedback):
    coord = lambda p: f"({p[0]}, {p[1]})"
    obstacles = ", ".join(coord(p) for p in world["obstacles"])
    return (
        f"repair: 6 by 6 grid. Start {coord(world['start'])}. Goal {coord(world['goal'])}. Obstacles {obstacles}. "
        f"Candidate: {' '.join(draft.split())}. Feedback: {feedback}."
    )


def layout(world):
    serial = json.dumps([6, 6, sorted(world["obstacles"])], separators=(",", ":"))
    return hashlib.sha256(serial.encode()).hexdigest()[:20]


def shape(grade):
    return {k: grade[k] for k in METRICS}


def check_path(c, runtime, width, arm):
    ids, ancestry, increments = c["token_ids"], c["beam_indices"], c["step_scores"]
    assert ids[0] == runtime["decoder_start_id"]
    n = sum(v >= 0 for v in ancestry)
    assert all(0 <= v < width for v in ancestry[:n]) and all(v == -1 for v in ancestry[n:])
    generated = ids[1 : 1 + n]
    assert n == len(generated) == c["generated_tokens"] == len(increments) and n <= 64
    sequence_score = c["sequence_score"]
    live = bool(
        n
        and ancestry[0] == 0
        and all(s is not None and math.isfinite(s) for s in increments)
        and sequence_score is not None
        and math.isfinite(sequence_score)
        and math.isclose(sum(increments) / n, sequence_score, rel_tol=2e-5, abs_tol=2e-5)
    )
    assert c["alive"] == live
    if not live:
        assert c["termination"] == "dead" and not c["eos"] and not c["at_limit"]
        return "dead"
    eos = runtime["eos_id"]
    ended = generated[-1] == eos
    assert eos not in generated[:-1]
    assert all(t in (runtime["pad_id"], eos) for t in ids[1 + n :])
    assert c["eos"] == ended and c["at_limit"] == (not ended and n == 64)
    assert ended or n == 64
    assert c["termination"] == ("eos" if ended else "limit")
    if arm in ("grammar4", "both4", "goal_eos4"):
        actions = generated[:-1] if ended else generated
        spellings = runtime["action_encodings"]
        # A multi-piece action can be cut in the middle on token 64. Recognize such prefixes
        # without completing the model's answer or discarding the partial output text.
        boundaries = {0}
        partial = False
        for offset in range(len(actions)):
            if offset not in boundaries:
                continue
            for value in spellings["initial" if offset == 0 else "continuation"].values():
                assert value
                tail = actions[offset : offset + len(value)]
                if tail == value:
                    boundaries.add(offset + len(value))
                elif len(tail) < len(value) and tail == value[: len(tail)]:
                    partial = True
        complete = len(actions) in boundaries
        assert c["complete_action_boundary"] == complete
        if complete:
            words = c["text"].split()
            assert all(w in MOVES for w in words)
            expected = [
                t
                for j, w in enumerate(words)
                for t in spellings["initial" if j == 0 else "continuation"][w]
            ]
            assert actions == expected
        else:
            assert partial and not ended and n == 64
    return "eos" if ended else "cap"


def inspect_pool(op, arm, world, dist, runtime):
    width = 16 if arm.endswith("16") else 4
    pool = op["pool"]
    assert len(pool) == width
    assert [c["rank"] for c in pool] == list(range(1, width + 1))
    assert sorted(c["return_index"] for c in pool) == list(range(1, width + 1))
    assert 0 < op["rounds"] <= 64 and op["beam_slots"] == op["rounds"] * width and op["seconds"] > 0
    assert 0 < op["input_tokens"] <= 512
    live = []
    for c in pool:
        status = check_path(c, runtime, width, arm)
        assert c["generated_tokens"] <= op["rounds"]
        grade = walk(world, c["text"], dist)
        assert c["execution"] == grade["execution"]
        if status == "dead":
            continue
        if arm in ("physical4", "physical16", "both4", "goal_eos4"):
            assert grade["execution"]["reason"] not in ("obstacle", "boundary")
        if status == "eos" and arm == "goal_eos4":
            assert grade["success"]
        live.append((c, grade, status))
    assert len(live) == op["live_count"] > 0
    assert [c for c, _, _ in live] == pool[: len(live)]
    assert [c for c, _, _ in live] == sorted(
        pool[: len(live)], key=lambda c: (-c["sequence_score"], c["return_index"])
    )
    chosen = next((v for v in live if v[1]["success"]), live[0])
    assert chosen[0]["rank"] == op["selected"]
    assert op["first_success"] == (chosen[0]["rank"] if chosen[1]["success"] else None)
    return live, chosen


def new_cost():
    return dict(
        calls=0,
        returned=0,
        candidates=0,
        dead=0,
        seconds=0.0,
        rounds=0,
        beam_slots=0,
        candidate_stops=Counter(),
        selected_stops=Counter(),
        failures=Counter(),
        selected_loops=0,
        selected_failed_loops=0,
        selected_eos_short_of_goal=0,
        first_success=Counter(),
        distinct=Counter(),
        optimal_pool=0,
    )


def accumulate(cost, op, live, chosen):
    cost["calls"] += 1
    cost["returned"] += len(op["pool"])
    cost["candidates"] += len(live)
    cost["dead"] += len(op["pool"]) - len(live)
    for k in ("seconds", "rounds", "beam_slots"):
        cost[k] += op[k]
    cost["candidate_stops"].update(v[2] for v in live)
    cost["distinct"][str(len({tuple(v[1]["actions"]) for v in live}))] += 1
    cost["optimal_pool"] += any(v[1]["optimal"] for v in live)
    cost["first_success"][str(op["first_success"] or "none")] += 1
    c, grade, stop = chosen
    cost["selected_stops"][stop] += 1
    loop = repeat_cell(grade)
    cost["selected_loops"] += loop
    if not grade["success"]:
        cost["failures"][why(grade)] += 1
        cost["selected_failed_loops"] += loop
        cost["selected_eos_short_of_goal"] += stop == "eos" and grade["execution"]["reason"] == "wrong_goal"


def inspect_case(r, s, runtime, group_cost):
    assert {k: v for k, v in r.items() if k != "arms"} == s
    world = s["world"]
    dist = distance(world)
    assert dist is not None and dist == s["distance"]
    cls = difficulty(world, dist)
    assert cls == s["difficulty"]
    direct = walk(world, s["draft"], dist)
    greedy = walk(world, s["greedy"], dist)
    assert diagnosis(direct) == s["feedback"]
    assert s["layout_id"] == layout(world)
    assert s["prompt"] == (None if direct["success"] else prompt(world, s["draft"], s["feedback"]))
    expected_arms = set() if direct["success"] else set(ARMS)
    assert set(r["arms"]) == expected_arms
    if direct["success"]:
        assert s["greedy"] == s["draft"]
    scores = {"direct": direct, "greedy": greedy}
    choices, stops = {}, {}
    for a in ARMS:
        if direct["success"]:
            scores[a] = scores["top1_" + a] = direct
            choices[a], stops[a] = None, "kept"
            continue
        op = r["arms"][a]
        live, chosen = inspect_pool(op, a, world, dist, runtime)
        scores[a], scores["top1_" + a] = chosen[1], live[0][1]
        choices[a], stops[a] = chosen[0]["rank"], chosen[2]
        accumulate(group_cost[a], op, live, chosen)
    return dict(
        id=s["id"],
        group=s["group"],
        layout_id=s["layout_id"],
        paired_id=s["paired_id"],
        reused_from=s["reused_from"],
        invalid=not direct["success"],
        difficulty=cls,
        distance=dist,
        first_error=why(direct),
        choices=choices,
        stops=stops,
        metrics={a: shape(v) for a, v in scores.items()},
        reasons={a: why(v) for a, v in scores.items()},
        loops={a: repeat_cell(v) for a, v in scores.items()},
    )


def totals(sample):
    methods = ("direct", "greedy", *ARMS, *("top1_" + a for a in ARMS))
    return {a: {k: sum(r["metrics"][a][k] for r in sample) for k in METRICS} for a in methods}


def contrasts(items):
    results = {}
    for a, b in (*CONTRASTS, *(("top1_" + arm, arm) for arm in ARMS)):
        ga = [r["id"] for r in items if r["metrics"][b]["success"] and not r["metrics"][a]["success"]]
        lo = [r["id"] for r in items if r["metrics"][a]["success"] and not r["metrics"][b]["success"]]
        changes = Counter(r["reasons"][a] + "→" + r["reasons"][b] for r in items)
        assert sum(changes.values()) == len(items)
        results[a + "_" + b] = dict(gain=ga, loss=lo, transitions=changes)
    return results


def bucket(items, key):
    groups = {}
    for label in sorted({r[key] for r in items}):
        subset = [r for r in items if r[key] == label]
        bad = [r for r in subset if r["invalid"]]
        groups[label] = dict(n=len(subset), invalid=len(bad), all=totals(subset), repair=totals(bad))
    return groups


def group_report(preds, sources, runtime):
    cost = {a: new_cost() for a in ARMS}
    items = [inspect_case(r, s, runtime, cost) for r, s in zip(preds, sources, strict=True)]
    invalid = [r for r in items if r["invalid"]]
    for a, c in cost.items():
        assert c["calls"] == len(invalid)
        assert c["returned"] == (16 if a.endswith("16") else 4) * c["calls"] == c["dead"] + c["candidates"]
        assert sum(c["candidate_stops"].values()) == c["candidates"]
        assert sum(c["selected_stops"].values()) == c["calls"]
    return dict(
        n=len(items),
        invalid=len(invalid),
        all=totals(items),
        repair=totals(invalid),
        contrasts=contrasts(invalid),
        by_difficulty=bucket(items, "difficulty"),
        by_reason=bucket(items, "first_error"),
        cost=cost,
        items=items,
    )


def inspect_maps(preds, sources, runtime):
    details = []
    cost = new_cost()
    for r, s in zip(preds, sources, strict=True):
        assert {k: v for k, v in r.items() if k != "outputs"} == s
        a, b = r["worlds"]
        assert a["start"] == b["start"] and a["goal"] == b["goal"] and a["obstacles"] != b["obstacles"]
        assert len(set(r["source_ids"])) == len(set(r["layouts"])) == 2 and len(r["outputs"]) == 2
        common = dict(a, obstacles=a["obstacles"] + b["obstacles"])
        assert distance(common) is None, r["id"]
        ds = [distance(w) for w in (a, b)]
        assert None not in ds
        first = [{action for action in MOVES if walk(w, action, d)["feasible"]} for w, d in zip((a, b), ds)]
        assert all(first) and first[0].isdisjoint(first[1]), r["id"]
        assert [sorted(actions) for actions in first] == s["legal_first_actions"]
        assert all(
            diagnosis(walk(w, s["draft"], d)) == s["feedback"] != "valid" for w, d in zip((a, b), ds)
        )
        assert [layout(w) for w in (a, b)] == s["layouts"]
        assert [prompt(w, s["draft"], s["feedback"]) for w in (a, b)] == s["prompts"]
        matrix, texts, actions, first_ok = [], [], [], []
        for i, op in enumerate(r["outputs"]):
            live, chosen = inspect_pool(op, "plain4", r["worlds"][i], ds[i], runtime)
            accumulate(cost, op, live, chosen)
            cell = []
            for c, grade, stop in live:
                replayed = [walk(w, c["text"], d) for w, d in zip((a, b), ds)]
                assert c["on_maps"] == [g["execution"] for g in replayed]
                result = [g["success"] for g in replayed]
                assert not all(result)
                cell.append(result)
            texts.append([c["text"] for c, _, _ in live])
            actions.append([tuple(g["actions"]) for _, g, _ in live])
            head = " ".join(actions[-1][0][:1])
            first_ok.append([walk(w, head, d)["feasible"] for w, d in zip((a, b), ds)])
            matrix.append(cell)
        own = [[c[i] for c in matrix[i]] for i in range(2)]
        cross = [[c[1 - i] for c in matrix[i]] for i in range(2)]
        shared = set(actions[0]) & set(actions[1])
        reranked = sorted(
            " ".join(route) for route in shared if actions[0].index(route) != actions[1].index(route)
        )
        details.append(
            dict(
                id=r["id"],
                source_ids=r["source_ids"],
                layouts=r["layouts"],
                same_count=len(a["obstacles"]) == len(b["obstacles"]),
                raw_top_changed=texts[0][0] != texts[1][0],
                route_top_changed=actions[0][0] != actions[1][0],
                first_action_changed=actions[0][0][:1] != actions[1][0][:1],
                top_first_correct_both=all(first_ok[i][i] and not first_ok[i][1 - i] for i in range(2)),
                top_first_legal=first_ok,
                pool_order_changed=actions[0] != actions[1],
                pool_set_changed=set(actions[0]) != set(actions[1]),
                shared_routes_reranked=reranked,
                top_own=[v[0] for v in own],
                top_cross=[v[0] for v in cross],
                pool_own=[any(v) for v in own],
                pool_cross=[any(v) for v in cross],
                cross_matrix=matrix,
                own_ranks=[[k for k, x in enumerate(v, 1) if x] for v in own],
                cross_ranks=[[k for k, x in enumerate(v, 1) if x] for v in cross],
            )
        )

    def counts(sample):
        val = {
            k: sum(r[k] for r in sample)
            for k in (
                "raw_top_changed",
                "route_top_changed",
                "first_action_changed",
                "top_first_correct_both",
                "pool_order_changed",
                "pool_set_changed",
            )
        }
        val.update(n=len(sample), shared_reranked=sum(bool(r["shared_routes_reranked"]) for r in sample))
        for k in ("top_own", "top_cross", "pool_own", "pool_cross"):
            val[k] = sum(sum(r[k]) for r in sample)
            val[k + "_both"] = sum(all(r[k]) for r in sample)
        return val

    return dict(
        all=counts(details),
        equal_wall_counts=counts([r for r in details if r["same_count"]]),
        pairs=details,
        cost=cost,
    )


def check_p2(folder, sources, manifest):
    """Optional check against the published companion Part 2 JSONLs, including archived scores."""
    for group in dict.fromkeys(r["group"] for r in sources):
        path = folder / (group + ".jsonl")
        assert digest(path) == manifest["p2"]["groups"][group], path
        expected = [r for r in sources if r["group"] == group]
        for r, s in zip(rows(path), expected, strict=True):
            assert all(
                r[k] == s[k]
                for k in (
                    "id",
                    "world",
                    "draft",
                    "paired_id",
                    "reused_from",
                    "layout_id",
                    "distance",
                    "difficulty",
                )
            )
            branch = r["symbolic"]
            assert (branch["final"], branch["feedback"]) == (s["greedy"], s["feedback"])
            assert (branch["repair"]["input"] if branch["repair"] else None) == s["prompt"]
            for text, score in ((s["draft"], r["direct"]), (s["greedy"], branch["score"])):
                assert score == walk(s["world"], text, s["distance"])


def verify_pairs(groups, sources):
    by_id = {s["id"]: s for s in sources if s["group"] == "single"}
    single = {r["id"]: r for r in groups["single"]["items"]}
    double = groups["double"]["items"]
    assert sorted(r["paired_id"] for r in double) == sorted(single)
    double_inputs = {s["id"]: s for s in sources if s["group"] == "double"}
    for r in double:
        p = single[r["paired_id"]]
        a, b = by_id[p["id"]], double_inputs[r["id"]]
        assert all(a[k] == b[k] for k in ("world", "distance", "layout_id", "difficulty"))
        assert p["invalid"] == r["invalid"]
        if r["invalid"]:
            assert p["reused_from"] is None and r["reused_from"] is None and a["draft"] != b["draft"]
        else:
            assert a["draft"] == b["draft"] and r["reused_from"] == p["id"]
            assert all(r[k] == p[k] for k in ("metrics", "loops", "stops", "choices", "reasons"))
    invalid = [r for r in double if r["invalid"]]
    return dict(
        n=len(double),
        invalid=len(invalid),
        shared_controls=len(double) - len(invalid),
        outcomes={
            a: Counter(single[r["paired_id"]]["reasons"][a] + "→" + r["reasons"][a] for r in invalid)
            for a in ("direct", "greedy", *ARMS)
        },
    )


def unique(records):
    return len(records) == len({r["id"] for r in records})


def inspect_diagnostics(profile, inventory, probes, regular, stage):
    registered = profile["generation_pair_ids"]
    ver_ids = profile["verification_pair_ids"]
    assert profile["source"] == (
        "p1_additional_diagnostic" if stage == "test" else "p1_development_diagnostic"
    )
    assert len(set(registered)) == len(registered) and len(set(ver_ids)) == len(ver_ids)
    assert set(registered).isdisjoint(ver_ids) and sorted(registered) == sorted(r["id"] for r in inventory)
    assert [r["id"] for r in inventory if r["accepted"]] == [p["id"] for p in probes]
    ids = {s["id"] for s in regular}
    generation_ids = {rid for pair in inventory for rid in pair["source_ids"]}
    assert len(generation_ids) == 2 * len(registered) and generation_ids.isdisjoint(ids)
    for r in inventory:
        assert r["probe_kind"] == "generation" and r["accepted"] == (r["reason"] == "eligible")
        if r["accepted"]:
            assert not r["common_solution"]
    assert all(p["probe_kind"] == "generation" for p in probes)
    verification = profile["verification_rows"]
    assert unique(verification) and {r["id"] for r in verification}.isdisjoint(ids | generation_ids)
    if stage == "test":
        assert len(registered) == len(ver_ids) == 8 and len(verification) == 2 * len(ver_ids)
    grouped = {}
    class_counts = Counter()
    confusion = Counter()
    details = []
    step_hits = reason_hits = 0
    for r in verification:
        assert r["pair_id"] in ver_ids
        grouped.setdefault(r["pair_id"], []).append(r)
        d = distance(r["world"])
        assert d is not None
        ex = walk(r["world"], r["candidate"], d)["execution"]
        gold = "valid" if ex["success"] else "invalid"
        assert r["gold"] == gold
        raw = r["prediction"].strip()
        match = re.fullmatch(
            r"invalid\s*\|\s*step\s*=\s*([1-9][0-9]*)\s*\|\s*reason\s*=\s*(obstacle|boundary|illegal_action|wrong_goal)",
            raw,
        )
        label = "valid" if raw == "valid" else ("invalid" if match else "unparseable")
        assert label == r["label"]
        class_counts[gold] += 1
        confusion[gold + "→" + label] += 1
        if gold == "invalid":
            step_hits += int(bool(match and int(match[1]) == ex["step"]))
            reason_hits += int(bool(match and match[2] == ex["reason"]))
        details.append(
            dict(
                id=r["id"],
                pair_id=r["pair_id"],
                prediction=r["prediction"],
                label=label,
                gold=gold,
                step=ex["step"],
                reason=ex["reason"],
                correct=gold == label,
            )
        )
    for name, pair in grouped.items():
        assert len(pair) <= 2, name
        if len(pair) == 2:
            a, b = pair
            u, v = a["world"], b["world"]
            assert (u["start"], u["goal"], a["candidate"]) == (v["start"], v["goal"], b["candidate"])
            walls, other = set(map(tuple, u["obstacles"])), set(map(tuple, v["obstacles"]))
            assert len(walls - other) == len(other - walls) == 1 and {a["gold"], b["gold"]} == {
                "valid",
                "invalid",
            }
            assert all(d["reason"] in (None, "obstacle") for d in details if d["pair_id"] == name)
    pairs = [p for p in grouped.values() if len(p) == 2]
    correct = sum(d["correct"] for d in details)
    f1 = []
    for label in ("valid", "invalid"):
        denom = class_counts[label] + sum(d["label"] == label for d in details)
        f1.append(2 * confusion.get(label + "→" + label, 0) / denom if denom else 0.0)
    return dict(
        source=profile["source"],
        generation_prediction_source=profile["generation_prediction_source"],
        registered_generation_pairs=registered,
        registered_verification_pairs=ver_ids,
        inventory_reasons=Counter(r["reason"] for r in inventory),
        verification=dict(
            n=len(details),
            pairs=len(pairs),
            correct=correct,
            accuracy=correct / len(details) if details else None,
            macro_f1=sum(f1) / 2 if details else None,
            both_correct=sum(all(r["label"] == r["gold"] for r in p) for p in pairs),
            invalid=class_counts["invalid"],
            correct_step=step_hits,
            correct_reason=reason_hits,
            confusion=confusion,
            items=details,
        ),
    )


def audit(out, inputs, stage, p2=None):
    manifest_path = inputs / (stage + ".manifest.json")
    manifest = read(manifest_path)
    assert manifest["stage"] == stage and manifest["run_id"] == RUN
    expected = manifest["datasets"][stage]
    main_input, probe_input = inputs / (stage + ".jsonl"), inputs / (stage + ".probes.jsonl")
    inventory_input = inputs / (stage + ".inventory.jsonl")
    assert digest(main_input) == expected["inputs_sha256"]
    assert digest(probe_input) == expected["probes_sha256"]
    assert digest(inventory_input) == expected["inventory_sha256"]
    src, probe_src = rows(main_input), rows(probe_input)
    inventory = rows(inventory_input)
    assert unique(inventory)
    diagnostics = inspect_diagnostics(manifest["diagnostic_profile"], inventory, probe_src, src, stage)
    assert manifest["counts"] == dict(rows=len(src), pairs=len(probe_src), inspected_pairs=len(inventory))
    if p2:
        check_p2(p2, src, manifest)
    run_path = out / (stage + ".runtime.json")
    runtime = read(run_path)
    binding = runtime["binding"]
    assert manifest["model"] == runtime["model"] == binding["model"]
    assert runtime["seed"] == manifest["seed"] == binding["seed"]
    assert runtime["model"]["checkpoint_sha256"] == manifest["hashes"][runtime["model"]["checkpoint"]]
    assert manifest["run_id"] == manifest["p2"]["run_id"] == binding["run_id"] and binding["stage"] == stage
    for k, v in (
        ("inputs_sha256", main_input),
        ("probes_sha256", probe_input),
        ("manifest_sha256", manifest_path),
    ):
        assert binding[k] == digest(v)
    for name, value in binding["code"].items():
        assert digest(HERE / name) == value, name
    assert runtime["decode"]["length_penalty"] == 1.0 and runtime["decode"]["max_new_tokens"] == 64
    assert not runtime["decode"]["do_sample"] and not runtime["renormalize_logits"]
    assert set(runtime["arms"]) == set(ARMS)
    for form in ("initial", "continuation"):
        enc = runtime["action_encodings"][form]
        assert set(enc) == set(MOVES)
        assert len({tuple(token_ids) for token_ids in enc.values()}) == 4
        assert all(
            ids and not {runtime["eos_id"], runtime["pad_id"]}.intersection(ids) for ids in enc.values()
        )
    main_path, probe_path = out / (stage + ".pools.jsonl"), out / (stage + ".probes.jsonl")
    assert runtime["output_hashes"] == {p.name: digest(p) for p in (main_path, probe_path)}
    preds, probes = rows(main_path), rows(probe_path)
    assert all(map(unique, (src, probe_src, preds, probes)))
    assert [(r["group"], r["id"]) for r in preds] == [(s["group"], s["id"]) for s in src]
    names = {r["group"] for r in src}
    assert names == ({"dev"} if stage == "dev" else {"single", "double", "generated"})
    regular = [r for r in src if r["group"] != "double"]
    generated = [r for r in regular if r["source_task"] == "generate"]
    assert Counter(r["difficulty"] for r in generated) == {"A": 16, "B": 12, "C": 12}
    assert all(
        r["group"] == ("dev" if stage == "dev" else "generated") and not r.get("generation_pair_id")
        for r in generated
    )
    if stage == "test":
        assert Counter(r["source_task"] for r in regular) == {"generate": 40, "verify": 64, "repair": 64}
    assert [r["id"] for r in probe_src] == [r["id"] for r in probes]
    groups = {
        g: group_report([r for r in preds if r["group"] == g], [s for s in src if s["group"] == g], runtime)
        for g in sorted(names)
    }
    maps = inspect_maps(probes, probe_src, runtime)
    maps["inventory"] = len(inventory)
    maps["original_matches"] = sum(r["native_match"] and r["accepted"] for r in inventory)
    paired = verify_pairs(groups, src) if stage == "test" else {}
    if paired:
        assert paired["invalid"] == 96 and paired["shared_controls"] == 32
    return dict(
        stage=stage,
        run_id=manifest["run_id"],
        model=manifest["model"],
        groups=groups,
        pairs=paired,
        diagnostics=diagnostics,
        maps=maps,
        hashes={p.name: digest(p) for p in (run_path, main_path, probe_path)},
        input_hashes={p.name: digest(p) for p in (manifest_path, main_input, probe_input, inventory_input)},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("dev", "test"))
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--inputs", type=Path, default=HERE / "inputs")
    p.add_argument(
        "--p2",
        type=Path,
        help="Also verify the original Part 2 results directory against its recorded digests",
    )
    args = p.parse_args()
    out = args.out.resolve()
    started = time.process_time()
    if args.stage == "test":
        from contract import check_lock

        lock = check_lock(out)
        assert (
            read(out / "dev.runtime.json")["finish"]
            <= lock["utc"]
            <= read(out / "test.runtime.json")["start"]
        )
        assert lock["model"] == read(args.inputs / "test.manifest.json")["model"]
    result = audit(out, args.inputs.resolve(), args.stage, args.p2)
    path = out / (args.stage + ".audit.json")
    first = not path.exists() and not Path(str(path) + ".gz").exists()
    save(path, result)
    if first:
        save(out / (args.stage + ".cpu.json"), dict(seconds=time.process_time() - started))
    for g, v in result["groups"].items():
        print(g, {a: v["all"][a]["success"] for a in ("direct", "greedy", *ARMS)}, "of", v["n"])
    print("map pairs:", result["maps"]["all"]["n"])


if __name__ == "__main__":
    main()
