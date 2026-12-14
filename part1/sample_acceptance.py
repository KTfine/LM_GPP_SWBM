"""Blind trace calculation on seeded train/dev examples before data freeze."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

from independent_check import DELTAS, fixed_routes, landscape, read, shortest, step

SEED = 405106


def expected(r, actions):
    p = tuple(r["start"])
    blocked = landscape(r)
    trajectory = [list(p)]
    index = reason = attempted = None
    for index, action in enumerate(actions, 1):
        nxt, reason = step(p, action, blocked)
        if reason:
            if action in DELTAS:
                dr, dc = DELTAS[action]
                attempted = [p[0] + dr, p[1] + dc]
            break
        p = nxt
        trajectory.append(list(p))
    else:
        index = None
        if p != tuple(r["goal"]):
            index, reason = len(actions) + 1, "wrong_goal"
    return dict(success=reason is None, feasible=reason in (None, "wrong_goal"),
                step=index, reason=reason, trajectory=trajectory, attempted=attempted)


def collect(data, extra, out):
    rng = random.Random(SEED)
    records = []
    items = read(data / "train.jsonl") + read(data / "dev.jsonl")
    def sample(label, options):
        r = rng.choice(sorted(options, key=lambda x:x["id"]))
        records.append((label, r))
    for difficulty in "ABC":
        sample("generate " + difficulty, [r for r in items if r["task"] == "generate" and r["difficulty"] == difficulty])
    sample("valid but suboptimal verification", [r for r in items if r["task"] == "verify" and r["execution"]["success"]
                         and len(r["candidate"]) > r["distance"]])
    for why in ("obstacle", "boundary", "illegal_action", "wrong_goal"):
        for task in ("verify", "repair"):
            sample(task + " " + why, [r for r in items if r["task"] == task and r["execution"]["reason"] == why])
    for group, path, paired_key in extra:
        examples = read(path)
        if paired_key:
            pairs = defaultdict(list)
            for r in examples:
                if r.get(paired_key):
                    pairs[r[paired_key]].append(r)
            key = rng.choice(sorted(pairs))
            assert len(pairs[key]) == 2
            records.extend((group + " " + key, r) for r in pairs[key])
        else:
            sample(group, [r for r in examples if r.get("candidate") and not r["execution"]["success"]])
    blind = []
    for label, r in records:
        fields = {k:r[k] for k in ("id", "task", "start", "goal", "obstacles", "reference")}
        if r["task"] != "generate":
            fields["candidate"] = r["candidate"]
        actions = r["reference"] if r["task"] == "generate" else r["candidate"]
        hv, vh = fixed_routes(r)
        blind.append(dict(stratum=label, **fields, actions=actions,
                          legal_first_steps=[a for a in DELTAS if step(r["start"], a, landscape(r))[1] is None],
                          optimal_distance=shortest(r), expected=expected(fields, actions),
                          horizontal_then_vertical=expected(fields, hv), vertical_then_horizontal=expected(fields, vh)))
        if r.get("single_checks"):
            blind[-1]["separate_edits"] = [dict(actions=s["candidate"], edit=s["edit"],
                expected=expected(fields, s["candidate"])) for s in r["single_checks"]]
    # Write the independent expectations before invoking the project executor.
    out.mkdir(parents=True, exist_ok=True)
    (out/"sample_expectations.json").write_text(json.dumps(blind, ensure_ascii=False, indent=2), encoding="utf-8",newline="\n")
    from grid import execute, official
    comparison = []
    for rec, (_, original) in zip(blind, records):
        result = execute(rec, rec["actions"])
        assert result == rec["expected"], rec["id"]
        assert execute(rec, rec["reference"])["success"] and len(rec["reference"]) == rec["optimal_distance"]
        h,v=fixed_routes(rec)
        assert execute(rec,h)==rec["horizontal_then_vertical"]
        assert execute(rec,v)==rec["vertical_then_horizontal"]
        assert set(rec["legal_first_steps"]) == set(original["legal_first_steps"])
        if rec["task"] != "generate":
            assert result == original["execution"]
        for single, saved in zip(rec.get("separate_edits", []), original.get("single_checks", [])):
            assert single["expected"] == execute(rec, single["actions"]) == saved["execution"]
            assert not single["expected"]["success"]
        official_code = official(rec, rec["actions"])
        comparison.append(dict(id=rec["id"], agreement=True, official_code=official_code,
                               wrapper_result=result, edits=original.get("edits", [])))
    (out/"sample_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8",newline="\n")
    print(f"Checked {len(comparison)} seeded train/dev examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dev-double", type=Path, required=True)
    parser.add_argument("--dev-collision-pairs", type=Path, required=True)
    parser.add_argument("--dev-generation-pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.data, [("dev double edit", args.dev_double, None),
                        ("dev wall change", args.dev_collision_pairs, "pair_id"),
                        ("dev generation pair", args.dev_generation_pairs, "generation_pair_id")], args.out)
