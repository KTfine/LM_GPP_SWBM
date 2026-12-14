"""Recount evidence using a separate implementation of the 6x6 rules.

Run from any directory. With --judged, also verify model metrics and compare
the two fixed routes with the individual outputs of the selected checkpoint.
"""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DELTAS = {"left": (0, -1), "right": (0, 1), "down": (1, 0), "up": (-1, 0)}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def landscape(row):
    return frozenset(tuple(p) for p in row["obstacles"])


def step(position, action, blocks):
    if action not in DELTAS:
        return position, "illegal_action"
    dr, dc = DELTAS[action]
    r, c = position[0] + dr, position[1] + dc
    if min(r, c) < 0 or max(r, c) >= 6:
        return position, "boundary"
    if (r, c) in blocks:
        return position, "obstacle"
    return (r, c), None


def replay(row, actions):
    pos, blocks = tuple(row["start"]), landscape(row)
    for index, token in enumerate(actions, 1):
        pos, error = step(pos, token, blocks)
        if error:
            return index, error
    if pos != tuple(row["goal"]):
        return len(actions) + 1, "wrong_goal"
    return None, None


def shortest(row):
    start, goal, blocks = tuple(row["start"]), tuple(row["goal"]), landscape(row)
    todo = deque([(start, 0)])
    visited = {start}
    while todo:
        pos, dist = todo.popleft()
        if pos == goal:
            return dist
        for token in DELTAS:
            other, err = step(pos, token, blocks)
            if err is None and other not in visited:
                visited.add(other)
                todo.append((other, dist + 1))
    raise AssertionError(row["id"])


def fixed_routes(row):
    dr, dc = (b - a for a, b in zip(row["start"], row["goal"]))
    h = ["right" if dc >= 0 else "left"] * abs(dc)
    v = ["down" if dr >= 0 else "up"] * abs(dr)
    return h + v, v + h


def apply_changes(route, edits):
    """Emit the edited sequence forward in the coordinates of the original path."""
    offsets = {e["offset"]: e for e in edits}
    assert len(offsets) == len(edits)
    assert all(0 <= i < len(route) or (i == len(route) and e["op"] == "insert") for i, e in offsets.items())
    result = []
    for i in range(len(route) + 1):
        e = offsets.get(i)
        if e and e["op"] == "truncate":
            break
        if e and e["op"] in ("replace", "insert"):
            result.append(e["value"])
        if i < len(route) and (e is None or e["op"] == "insert"):
            result.append(route[i])
    return result


def verify_data(data):
    layouts, report = {}, {}
    inputs = defaultdict(list)
    paired_regular = {}
    heldout_base = set()
    for name, expected_count in (
        ("train", 4000),
        ("dev", 200),
        ("test", 168),
        ("ood", 128),
        ("gen_diagnostic", 16),
        ("diagnostic", 16),
    ):
        rows = read(data / (name + ".jsonl"))
        assert len(rows) == expected_count and len({r["id"] for r in rows}) == len(rows)
        assert len({r["input"] for r in rows}) == len(rows)
        layouts[name] = {landscape(r) for r in rows}
        if name in ("test", "gen_diagnostic", "diagnostic"):
            bases = {(landscape(r), tuple(r["start"]), tuple(r["goal"])) for r in rows}
            assert len(bases) == len(rows) and bases.isdisjoint(heldout_base), name
            heldout_base.update(bases)
        tasks = Counter()
        gen_classes = Counter()
        pairs = defaultdict(list)
        fixed = Counter()
        cross = defaultdict(Counter)
        errors = defaultdict(Counter)
        valid = defaultdict(Counter)
        for r in rows:
            cross[r["task"]][r["difficulty"]] += 1
            tasks[r["task"]] += 1
            cell = lambda p: f"({p[0]}, {p[1]})"
            allowed = (
                r["task"]
                + ": 6 by 6 grid. Start "
                + cell(r["start"])
                + ". Goal "
                + cell(r["goal"])
                + ". Obstacles "
                + ", ".join(map(cell, r["obstacles"]))
                + "."
            )
            if r["task"] != "generate":
                if name != "diagnostic":
                    assert replay(r, r["base_route"])[1] is None
                    assert apply_changes(r["base_route"], r["edits"]) == r["candidate"]
                    if name == "test":
                        paired_regular[r["id"]] = r
                    if name == "ood":
                        source = paired_regular[r["paired_id"]]
                        assert all(
                            source[k] == r[k]
                            for k in ("start", "goal", "obstacles", "base_route", "task", "difficulty")
                        )
                        if not source["execution"]["success"]:
                            assert len(r["edits"]) == 2 and r["candidate"] != source["candidate"]
                            assert replay(r, r["candidate"])[1] is not None
                            for edit, record in zip(r["edits"], r["single_checks"], strict=True):
                                solo = apply_changes(r["base_route"], [edit])
                                assert solo == record["candidate"] and replay(r, solo)[1] is not None
                        else:
                            assert r["input"] == source["input"]
                    elif r["execution"]["success"]:
                        assert not r["edits"]
                    else:
                        assert len(r["edits"]) == 1
                at, why = replay(r, r["candidate"])
                diagnosis = f"invalid | step={at} | reason={why}" if why else "valid"
                allowed += " Candidate: " + " ".join(r["candidate"]) + "."
                if r["task"] == "repair":
                    assert why
                    allowed += " Feedback: " + diagnosis + "."
            assert allowed == r["input"]
            gold = diagnosis if r["task"] == "verify" else " ".join(r["reference"])
            assert gold == r["target"]
            inputs[allowed].append((name, r["id"], gold))
            assert replay(r, r["reference"])[1] is None, r["id"]
            assert shortest(r) == len(r["reference"]) == r["distance"], r["id"]
            horiz, vert = fixed_routes(r)
            h, v = (replay(r, x)[1] is None for x in (horiz, vert))
            diff = "A" if h or v else ("B" if len(horiz) == r["distance"] else "C")
            assert r["id"].startswith(("abc1-", "d8-"))
            assert (r["horizontal_first_success"], r["vertical_first_success"]) == (h, v)
            assert r["both_fixed_fail"] == (not h and not v)
            assert r["manhattan"] == len(horiz)
            assert diff == r["difficulty"], r["id"]
            if r["task"] == "generate":
                gen_classes[diff] += 1
                fixed["HV" if h and v else "H" if h else "V" if v else "neither"] += 1
                if r.get("generation_pair_id"):
                    pairs[r["generation_pair_id"]].append(r)
            else:
                at, why = replay(r, r["candidate"])
                ex = r["execution"]
                assert ex["success"] == (why is None), r["id"]
                if why:
                    errors[r["task"], diff][why] += 1
                    assert (at, why) == (ex["step"], ex["reason"]), r["id"]
                elif r["task"] == "verify":
                    valid[diff]["shortest" if len(r["candidate"]) == r["distance"] else "detour"] += 1
        for key, (a, b) in pairs.items():
            assert a["start"] == b["start"] and a["goal"] == b["goal"] and landscape(a) != landscape(b), key
            first = [
                {action for action in DELTAS if step(r["start"], action, landscape(r))[1] is None}
                for r in (a, b)
            ]
            assert all(first) and not first[0].intersection(first[1]), key
        if name == "gen_diagnostic":
            assert len(pairs) == 8 and tasks == {"generate": 16}
        if name in ("dev", "test"):
            assert not pairs
        if name == "ood":
            assert {r["paired_id"] for r in rows} == set(paired_regular)
        if name == "diagnostic":
            diagnostic = defaultdict(list)
            for r in rows:
                diagnostic[r["pair_id"]].append(r)
            assert len(diagnostic) == 8
            for key, group in diagnostic.items():
                a, b = sorted(group, key=lambda r: r["id"])
                assert all(a[k] == b[k] for k in ("start", "goal", "candidate")), key
                assert len(landscape(a) - landscape(b)) == len(landscape(b) - landscape(a)) == 1
                assert replay(a, a["candidate"])[1] is None and replay(b, b["candidate"])[1] == "obstacle"
        if name in ("train", "dev", "test"):
            assert len({(landscape(r), tuple(r["start"]), tuple(r["goal"])) for r in rows}) == len(rows)
            vnum = {"train": (1120, 240, 240), "dev": (32, 24, 24), "test": (24, 20, 20)}[name]
            rnum = {"train": (840, 180, 180), "dev": (32, 24, 24), "test": (24, 20, 20)}[name]
            reasons = ("obstacle", "boundary", "illegal_action", "wrong_goal")
            for cls, nv, nr in zip("ABC", vnum, rnum):
                assert cross["verify"][cls] == nv and cross["repair"][cls] == nr
                assert valid[cls] == {"shortest": nv // 4, "detour": nv // 4}
                invalid = (nv // 8,) * 4
                if name == "test" and cls in ("B", "C"):
                    invalid = (3, 3, 2, 2) if cls == "B" else (2, 2, 3, 3)
                assert [errors["verify", cls][w] for w in reasons] == list(invalid)
                assert all(errors["repair", cls][w] == nr // 4 for w in reasons)
            quota = (600, 300, 300) if name == "train" else (16, 12, 12)
            assert tuple(gen_classes[k] for k in "ABC") == quota
            assert fixed["neither"] == gen_classes["B"] + gen_classes["C"]
            assert fixed["H"] + fixed["V"] + fixed["HV"] == gen_classes["A"]
        report[name] = dict(
            tasks=dict(tasks),
            layouts=len(layouts[name]),
            fixed_route_cross=dict(fixed),
            generation_classes=dict(gen_classes),
            disjoint_first_move_pairs=len(pairs),
            task_classes=cross,
            valid_by_class=valid,
            first_errors={f"{t}/{cls}": c for (t, cls), c in errors.items()},
        )
    for earlier, later in (
        ("train", "dev"),
        ("train", "test"),
        ("dev", "test"),
        ("train", "ood"),
        ("dev", "ood"),
        ("train", "diagnostic"),
        ("dev", "diagnostic"),
        ("train", "gen_diagnostic"),
        ("dev", "gen_diagnostic"),
    ):
        assert layouts[earlier].isdisjoint(layouts[later]), (earlier, later)
    duplicates = [v for v in inputs.values() if len(v) > 1]
    assert len(duplicates) == 32 and all(
        len(v) == 2 and {i[0] for i in v} == {"test", "ood"} and {i[2] for i in v} == {"valid"}
        for v in duplicates
    )
    report["input_audit"] = dict(
        all_rows=sum(len(v) for v in inputs.values()),
        unique_inputs=len(inputs),
        repeated_valid_id_ood_controls=len(duplicates),
        unexpected_duplicates=0,
        off_template_inputs=0,
    )
    return report


def verify_development_diagnostics(data):
    preview = data.parent / "data_preview"
    forbidden = {
        landscape(r)
        for name in ("train", "test", "diagnostic", "gen_diagnostic")
        for r in read(data / f"{name}.jsonl")
    }
    bases = {(landscape(r), tuple(r["start"]), tuple(r["goal"])) for r in read(preview / "dev.jsonl")}
    for name, key in (("diagnostic", "pair_id"), ("gen_diagnostic", "generation_pair_id")):
        groups = defaultdict(list)
        for r in read(preview / f"{name}.jsonl"):
            base = landscape(r), tuple(r["start"]), tuple(r["goal"])
            assert base not in bases and landscape(r) not in forbidden
            bases.add(base)
            assert replay(r, r["reference"])[1] is None and shortest(r) == r["distance"] > 0
            groups[r[key]].append(r)
        assert len(groups) == 8
        for a, b in groups.values():
            assert a["start"] == b["start"] and a["goal"] == b["goal"] and landscape(a) != landscape(b)
            if name == "gen_diagnostic":
                first = [
                    {act for act in DELTAS if step(r["start"], act, landscape(r))[1] is None}
                    for r in (a, b)
                ]
                assert all(first) and first[0].isdisjoint(first[1])
            else:
                assert a["candidate"] == b["candidate"] and len(landscape(a) ^ landscape(b)) == 2
                assert replay(a, a["candidate"])[1] is None and replay(b, b["candidate"])[1] == "obstacle"
    return {"gen_pairs": 8, "verification_pairs": 8, "cross_pool_layouts": 0, "duplicate_bases": 0}


def verify_predictions(path):
    rows = read(path)
    overlap, totals = Counter(), Counter()
    routes, gen_pairs = defaultdict(Counter), defaultdict(list)
    confusion = Counter()
    for r in rows:
        task, out = r["task"], r["prediction"]
        totals[task] += 1
        if task == "verify":
            at, why = replay(r, r["candidate"])
            truth = "invalid" if why else "valid"
            m = re.fullmatch(
                r"invalid\s*\|\s*step\s*=\s*([1-9][0-9]*)\s*\|\s*reason\s*=\s*(obstacle|boundary|illegal_action|wrong_goal)",
                out.strip(),
            )
            label = "invalid" if m else ("valid" if out.strip() == "valid" else "unparseable")
            confusion[truth, label] += 1
            if why:
                totals["invalid"] += 1
                totals["step"] += bool(m and int(m[1]) == at)
                totals["reason"] += bool(m and m[2] == why)
            continue
        actions = out.split()
        _, why = replay(r, actions)
        ok = why is None and bool(actions)
        feasible = why in (None, "wrong_goal") and bool(actions) and all(t in DELTAS for t in actions)
        routes[task].update(
            success=int(ok), feasible=int(feasible), optimal=int(ok and len(actions) == r["distance"])
        )
        assert (ok, feasible) == (r["judge"]["success"], r["judge"]["feasible"]), r["id"]
        if task == "generate":
            h, v = fixed_routes(r)
            works = any(replay(r, candidate)[1] is None for candidate in (h, v))
            overlap["either_fixed_works"] += works
            overlap["model_success_and_either_fixed_works"] += ok and works
            overlap["model_success_and_both_fixed_fail"] += ok and not works
            overlap["model_success_exactly_one_of_fixed_routes"] += ok and (actions == h or actions == v)
            if r.get("generation_pair_id"):
                gen_pairs[r["generation_pair_id"]].append(ok)
    metrics = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))
    for task, counts in routes.items():
        for k, n in counts.items():
            assert n == metrics[task][k]["n"] and totals[task] == metrics[task][k]["total"], (path, task, k)
    if totals["verify"]:
        f1 = []
        for c in ("valid", "invalid"):
            tp = confusion[c, c]
            den = sum(n * ((a == c) + (b == c)) for (a, b), n in confusion.items())
            f1.append(2 * tp / den if den else 0.0)
        assert abs(sum(f1) / 2 - metrics["verify"]["macro_f1"]) < 1e-12
        for k in ("step", "reason"):
            m = metrics["verify"]["invalid"]["correct_" + k]
            assert totals[k] == m["n"] and totals["invalid"] == m["total"]
    return dict(
        file=str(path),
        counts=dict(totals),
        routes=routes,
        generation_fixed_overlap=overlap,
        generation_pair_success=sum(all(v) for v in gen_pairs.values()),
        pairs=len(gen_pairs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--judged", nargs="*", type=Path, default=[])
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    result = {
        "data": verify_data(a.data),
        "dev_panels": verify_development_diagnostics(a.data),
        "prediction_recounts": [verify_predictions(f) for f in a.judged],
    }
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
