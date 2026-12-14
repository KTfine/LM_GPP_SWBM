"""Produce and audit development previews and release-candidate JSONL files."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict, deque
from copy import deepcopy
from pathlib import Path
from grid import RAW, DELTAS, execute, shortest
from inventory import (
    ROOT,
    SEED,
    REVISION,
    SOURCES,
    PROTOCOL,
    layout_id,
    load_inventory,
    pairs,
    route_facts,
    summarize,
)

REASONS = ("obstacle", "boundary", "illegal_action", "wrong_goal")
SPLIT_COUNTS = {
    "train": ((600, 300, 300), 1600, 1200),
    "dev": ((16, 12, 12), 80, 80),
    "test": ((16, 12, 12), 64, 64),
}
BAD_TOKENS = ["jump", "wait", "turn", "back"]
INVERSE = dict(up="down", down="up", left="right", right="left")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row):
    return row["layout_id"], tuple(row["start"]), tuple(row["goal"])


def feedback(exe):
    if exe["success"]:
        return "valid"
    return f"invalid | step={exe['step']} | reason={exe['reason']}"


def render(row):
    def cell(coord):
        return f"({coord[0]}, {coord[1]})"

    map_text = (
        f"6 by 6 grid. Start {cell(row['start'])}. Goal {cell(row['goal'])}. "
        + "Obstacles "
        + ", ".join(map(cell, row["obstacles"]))
        + "."
    )
    task = row["task"]
    text = task + ": " + map_text
    if task != "generate":
        text += " Candidate: " + " ".join(row["candidate"]) + "."
    if task == "repair":
        text += " Feedback: " + feedback(row["execution"]) + "."
    return text


def complete(row):
    row["input"] = render(row)
    row["target"] = feedback(row["execution"]) if row["task"] == "verify" else " ".join(row["reference"])
    return row


def detour(row, rng):
    route = row["reference"]
    path = execute(row, route)["trajectory"]
    pos = rng.randrange(len(path))
    base = path[pos]
    out = []
    # Walk one to three valid edges, then retrace. Position includes route endpoints.
    for _ in range(rng.randint(1, 3)):
        legal = [a for a in DELTAS if execute(dict(row, start=base), [a])["feasible"]]
        prefer = [a for a in legal if not out or a != INVERSE[out[-1]]]
        step = rng.choice(prefer or legal)
        d = DELTAS[step]
        base = [base[0] + d[0], base[1] + d[1]]
        out.append(step)
    loop = out + [INVERSE[a] for a in reversed(out)]
    return route[:pos] + loop + route[pos:], {"offset": pos, "loop": loop}


def materialize(route, edits):
    # Offsets point into the unchanged base. An insertion precedes the indexed action.
    result = list(route)
    for edit in sorted(edits, key=lambda e: e["offset"], reverse=True):
        i, op = edit["offset"], edit["op"]
        if op == "truncate":
            del result[i:]
        elif op == "delete":
            del result[i]
        elif op == "insert":
            result.insert(i, edit["value"])
        else:
            result[i] = edit["value"]
    return result


def proposals(route, rng, wanted):
    edits = []
    for i in range(len(route) + 1):
        vocab = [rng.choice(BAD_TOKENS)] if wanted == "illegal_action" else list(DELTAS)
        if wanted is None:
            vocab += [rng.choice(BAD_TOKENS)]
        for v in vocab:
            edits.append(dict(op="insert", offset=i, value=v))
            if i < len(route) and route[i] != v:
                edits.append(dict(op="replace", offset=i, value=v))
        if i < len(route) and wanted != "illegal_action":
            edits.append(dict(op="delete", offset=i))
            if i:
                edits.append(dict(op="truncate", offset=i))
    # Uniform operation priority prevents insertion/replacement vocabulary size swamping deletion.
    rng.shuffle(edits)
    groups = defaultdict(list)
    for e in edits:
        groups[e["op"]].append(e)
    ops = list(groups)
    rng.shuffle(ops)
    return [e for op in ops for e in groups[op]]


def make_bad(row, route, wanted, rng, rejects):
    for e in proposals(route, rng, wanted):
        candidate = materialize(route, [e])
        if not candidate:
            rejects["empty_after_edit"] += 1
            continue
        result = execute(row, candidate)
        if result["reason"] == wanted:
            return dict(candidate=candidate, edits=[e], execution=result)
        rejects["candidate_valid" if result["success"] else "other_first_failure"] += 1
    return None


def double_edit(row, rng):
    route = row["base_route"]
    singles = []
    for e in proposals(route, rng, None):
        if e["op"] == "truncate":
            continue
        candidate = materialize(route, [e])
        result = execute(row, candidate)
        if candidate and not result["success"]:
            singles.append((e, candidate, result))
    rng.shuffle(singles)
    for e, c, s in singles:
        for f, d, t in singles:
            if e["offset"] == f["offset"]:
                continue
            both = materialize(route, [e, f])
            if not both or both in (row["candidate"], c, d):
                continue
            result = execute(row, both)
            if not result["success"]:
                return dict(
                    candidate=both,
                    edits=[e, f],
                    execution=result,
                    single_checks=[
                        dict(edit=e, candidate=c, execution=s),
                        dict(edit=f, candidate=d, execution=t),
                    ],
                )
    return None


def make_generation(pool, split, quotas, rng):
    rows, used, layouts, endpoints = [], set(), set(), set()
    remaining = dict(zip("ABC", quotas))
    count = 0
    if split != "train":
        candidates = pairs(pool)
        rng.shuffle(candidates)
        for a, b in candidates:
            if count == 12:
                break
            diffs = Counter([a["difficulty"], b["difficulty"]])
            ends = tuple(a["start"]), tuple(a["goal"])
            if ends in endpoints or any(r["layout_id"] in layouts for r in (a, b)):
                continue
            if any(remaining[k] < v for k, v in diffs.items()):
                continue
            count += 1
            endpoints.add(ends)
            for source in (a, b):
                layouts.add(source["layout_id"])
                remaining[source["difficulty"]] -= 1
                used.add(identity(source))
                rows.append(dict(source, generation_pair_id=f"abc1-{split}-gp-{count:02d}"))
    for group in "ABC":
        available = [r for r in pool if r["difficulty"] == group and identity(r) not in used]
        rng.shuffle(available)
        if split != "train":
            available.sort(key=lambda r: r["layout_id"] in layouts)
        for r in available:
            if remaining[group] == 0:
                break
            if split != "train" and (tuple(r["start"]), tuple(r["goal"])) in endpoints:
                continue
            rows.append(dict(r))
            used.add(identity(r))
            endpoints.add((tuple(r["start"]), tuple(r["goal"])))
            remaining[group] -= 1
        assert remaining[group] == 0
    for i, row in enumerate(rows, 1):
        row.update(id=f"abc1-{split}-g-{i:04d}", task="generate", split=split)
        complete(row)
    return rows, used


def predecessor_regular(pool, split, rejects):
    quotas, nv, nr = SPLIT_COUNTS[split]
    rng = random.Random(f"abc-cross-v1-{SEED}-{split}-regular")
    rows, used = make_generation(pool, split, quotas, rng)
    verify_quotas = {"train": (1120, 240, 240), "dev": (32, 24, 24), "test": (24, 20, 20)}[split]
    repair_quotas = {"train": (840, 180, 180), "dev": (32, 24, 24), "test": (24, 20, 20)}[split]
    demands = []
    bins = {}
    for cls, verify, repair in zip("ABC", verify_quotas, repair_quotas):
        options = [r for r in pool if r["difficulty"] == cls and identity(r) not in used]
        rng.shuffle(options)
        bins[cls] = deque(options)
        demands.extend([(cls, "verify", "shortest"), (cls, "verify", "detour")] * (verify // 4))
        invalid = (verify // 8,) * 4
        if split == "test" and cls in ("B", "C"):
            invalid = (3, 3, 2, 2) if cls == "B" else (2, 2, 3, 3)
        for why, num in zip(REASONS, invalid):
            demands.extend([(cls, "verify", why)] * num)
            demands.extend([(cls, "repair", why)] * (repair // 4))
    rng.shuffle(demands)
    counts = Counter()
    for cls, task, wanted in demands:
        bank = bins[cls]
        for _ in range(len(bank)):
            source = bank.popleft()
            row = dict(source)
            route = row["reference"]
            loop = None
            if wanted == "detour" or (wanted in REASONS and rng.random() < 0.5):
                route, loop = detour(row, rng)
            row.update(base_route=route, detour=loop, task=task, split=split)
            assert execute(row, route)["success"]
            if wanted in REASONS:
                update = make_bad(row, route, wanted, rng, rejects)
                if not update:
                    rejects["no_edit_for_requested_failure"] += 1
                    bank.append(source)
                    continue
                row.update(update)
                if split != "train" and not double_edit(row, random.Random(str(identity(row)))):
                    rejects["cannot_make_double_edit"] += 1
                    bank.append(source)
                    continue
            else:
                row.update(edits=[], candidate=route, execution=execute(row, route))
            counts[task] += 1
            row["id"] = f"abc1-{split}-{task[0]}-{counts[task]:04d}"
            rows.append(complete(row))
            used.add(identity(row))
            break
        else:
            raise AssertionError((split, cls, task, wanted))
    rng.shuffle(rows)
    return rows


def paired_ood(regular_rows, split):
    results = []
    rng = random.Random(f"abc-cross-v1-{SEED}-{split}-double")
    for row in regular_rows:
        if row["task"] == "generate":
            continue
        new = deepcopy(row)
        new.update(id=row["id"].replace("abc1-", "abc1-double-", 1), paired_id=row["id"], split="ood")
        if not row["execution"]["success"]:
            new.update(double_edit(row, rng))
        results.append(complete(new))
    return results


def resample_ordinary(pool, previous, split):
    """Fixed stratified random sample, independent of pair eligibility and earlier draws."""
    preserved = [r for r in previous if r["task"] != "generate"]
    used = {identity(r) for r in preserved}
    picked = []
    for group, n in zip("ABC", (16, 12, 12)):
        choices = [r for r in pool if r["difficulty"] == group and identity(r) not in used]
        rng = random.Random(f"{PROTOCOL}:{SEED}:{split}:ordinary:{group}")
        for candidate in rng.sample(choices, n):
            picked.append(
                complete(
                    dict(candidate, id=f"d8-{split}-g-{len(picked) + 1:04d}", task="generate", split=split)
                )
            )
    # Keep the verification/repair rows and their order exactly as generated before.
    replacement = iter(picked)
    return [next(replacement) if r["task"] == "generate" else r for r in previous]


def generation_diagnostics(pool, regular, split):
    used = {identity(r) for r in regular}
    eligible = [r for r in pool if identity(r) not in used]
    options = pairs(eligible)
    random.Random(f"{PROTOCOL}:{SEED}:{split}:gen-pairs").shuffle(options)

    def take(start, layouts, endpoints, chosen):
        if len(chosen) == 8:
            return chosen
        for i in range(start, len(options)):
            a, b = options[i]
            ends = tuple(a["start"]), tuple(a["goal"])
            pair_layouts = {a["layout_id"], b["layout_id"]}
            if ends in endpoints or not pair_layouts.isdisjoint(layouts):
                continue
            selection = take(i + 1, layouts | pair_layouts, endpoints | {ends}, chosen + [(a, b)])
            if selection:
                return selection
        return None

    selected = take(0, set(), set(), [])
    if not selected:
        raise ValueError(f"{split}: fewer than eight disjoint strict generation pairs")
    rows = []
    for i, group in enumerate(selected, 1):
        for j, r in enumerate(group):
            pair_id = f"d8-{split}-gp-{i:02d}"
            rows.append(
                complete(
                    dict(
                        r,
                        id=f"{pair_id}-{j}",
                        generation_pair_id=pair_id,
                        task="generate",
                        split="gen_diagnostic",
                    )
                )
            )
    return rows


def records_hash(rows):
    stream = hashlib.sha256()
    for r in rows:
        stream.update((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    return stream.hexdigest()


PREDECESSOR_HASHES = {
    "train": "53a1efba6cf7e0eafb8c8585e14e43799cc909f16fdc7860684f6a7ef9a9f31a",
    "dev": "10d6e1a00f643b0d6a643db32ca43b87f6347b976b2d42b4232b34cb2bd59aa5",
    "test": "6102065c359ace38a9898b55f8f0e340945cf49d6f6b3b6b3ee0d81701667bff",
    "ood": "cdc16aa8e220844e9943d332cfcec60df803a33179d125eaf6e00889180d54ae",
}


def diagnostic(pool, regular_rows, blocked_layouts, split):
    results = []
    rng = random.Random(f"{PROTOCOL}-{SEED}-{split}-diagnostic")
    block = set(blocked_layouts)
    used = {identity(r) for r in regular_rows}
    options = list(pool)
    rng.shuffle(options)
    used_layouts = set()
    for r in options:
        if identity(r) in used or r["layout_id"] in used_layouts:
            continue
        route = r["reference"]
        trace = execute(r, route)["trajectory"][1:-1]
        changes = [(old, new) for old in r["obstacles"] for new in trace]
        rng.shuffle(changes)
        for old, new in changes:
            obs = sorted([p for p in r["obstacles"] if p != old] + [new])
            lid = layout_id(obs)
            if lid in block or lid in used_layouts or (lid, tuple(r["start"]), tuple(r["goal"])) in used:
                continue
            changed = dict(r, obstacles=obs, layout_id=lid)
            ref = shortest(changed)
            if not ref:
                continue
            changed.update(route_facts(changed, ref))
            n = len(results) // 2 + 1
            for j, world in enumerate((r, changed)):
                row = dict(
                    world,
                    id=f"d8-{split}-map-{n:02d}-{j}",
                    task="verify",
                    split="diagnostic",
                    pair_id=f"d8-{split}-map-{n:02d}",
                    candidate=route,
                    execution=execute(world, route),
                    moved_obstacle=dict(old=old, new=new) if j else None,
                )
                assert row["execution"]["reason"] == ("obstacle" if j else None)
                results.append(complete(row))
            used_layouts.update((lid, r["layout_id"]))
            break
        if len(results) == 16:
            break
    assert len(results) == 16
    return results


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def audit(sets, preview):
    seen = {}
    for name, rows in sets.items():
        ids, inputs = set(), set()
        for r in rows:
            assert r["id"] not in ids and r["input"] not in inputs
            ids.add(r["id"])
            inputs.add(r["input"])
            assert seen.setdefault(r["input"], r["target"]) == r["target"]
            assert r["layout_id"] == layout_id(r["obstacles"])
            assert r["input"] == render(r)
            assert len(shortest(r)) == len(r["reference"]) == r["distance"]
            assert execute(r, r["reference"])["success"]
            if r["task"] != "generate":
                assert execute(r, r["candidate"]) == r["execution"]
            if r["task"] == "repair":
                assert not r["execution"]["success"]
            assert r["target"] == (
                feedback(r["execution"]) if r["task"] == "verify" else " ".join(r["reference"])
            )
            if r.get("edits"):
                assert materialize(r["base_route"], r["edits"]) == r["candidate"]
            if "single_checks" in r:
                assert len(r["edits"]) == 2 and len({e["offset"] for e in r["edits"]}) == 2
                for one in r["single_checks"]:
                    assert materialize(r["base_route"], [one["edit"]]) == one["candidate"]
                    assert (
                        execute(r, one["candidate"]) == one["execution"] and not one["execution"]["success"]
                    )
        if name in SPLIT_COUNTS:
            gen, nv, nr = SPLIT_COUNTS[name]
            assert len(rows) == sum(gen) + nv + nr and len({identity(r) for r in rows}) == len(rows)
            assert Counter(r["difficulty"] for r in rows if r["task"] == "generate") == dict(
                zip("ABC", gen)
            )
            for task, counts in [("verify", [nv // 8] * 4), ("repair", [nr // 4] * 4)]:
                failed = Counter(
                    r["execution"]["reason"]
                    for r in rows
                    if r["task"] == task and not r["execution"]["success"]
                )
                assert failed == dict(zip(REASONS, counts))
            valid = [r for r in rows if r["task"] == "verify" and r["execution"]["success"]]
            assert (
                len(valid) == nv // 2
                and sum(len(r["candidate"]) == r["distance"] for r in valid) == nv // 4
            )
    split_layouts = {k: {r["layout_id"] for r in v} for k, v in sets.items()}
    assert not (split_layouts["train"] & split_layouts["dev"])
    if not preview:
        for k in ("test", "ood", "diagnostic", "gen_diagnostic"):
            assert not ((split_layouts["train"] | split_layouts["dev"]) & split_layouts[k])
    origin = {r["id"]: r for r in sets["dev" if preview else "test"]}
    for r in sets["ood"]:
        base = origin[r["paired_id"]]
        assert all(
            r[k] == base[k] for k in ("start", "goal", "layout_id", "reference", "base_route", "task")
        )
        if base["execution"]["success"]:
            assert r["input"] == base["input"] and r["target"] == base["target"]
        else:
            assert (
                r["candidate"] != base["candidate"]
                and len(r["edits"]) == 2
                and not r["execution"]["success"]
            )
    forbidden = set()
    for name in ("dev" if preview else "test", "gen_diagnostic", "diagnostic"):
        ids = {identity(r) for r in sets[name]}
        assert len(ids) == len(sets[name]) and forbidden.isdisjoint(ids)
        forbidden.update(ids)
    assert not any("generation_pair_id" in r for r in sets["dev"])
    if not preview:
        assert not any("generation_pair_id" in r for r in sets["test"])
    by_pair = defaultdict(list)
    for r in sets["gen_diagnostic"]:
        by_pair[r["generation_pair_id"]].append(r)
    assert len(by_pair) == 8
    for a, b in by_pair.values():
        assert a["start"] == b["start"] and a["goal"] == b["goal"] and a["layout_id"] != b["layout_id"]
        assert not set(a["legal_first_steps"]) & set(b["legal_first_steps"])
    for a, b in zip(sets["diagnostic"][::2], sets["diagnostic"][1::2]):
        assert (
            a["pair_id"] == b["pair_id"]
            and a["start"] == b["start"]
            and a["goal"] == b["goal"]
            and a["candidate"] == b["candidate"]
        )
        oa, ob = set(map(tuple, a["obstacles"])), set(map(tuple, b["obstacles"]))
        assert (
            len(oa - ob) == len(ob - oa) == 1
            and a["execution"]["success"]
            and b["execution"]["reason"] == "obstacle"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--preview", action="store_true", help="Use development pool to exercise all paired tests."
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    pools, inventory = load_inventory()
    rejects = defaultdict(Counter)
    keys = ["train", "dev"] if args.preview else ["train", "dev", "test"]
    previous = {k: predecessor_regular(pools[k], k, rejects[k]) for k in keys}
    assert all(records_hash(v) == PREDECESSOR_HASHES[k] for k, v in previous.items())
    sets = {k: (previous[k] if k == "train" else resample_ordinary(pools[k], previous[k], k)) for k in keys}
    held = keys[-1]
    sets["ood"] = paired_ood(sets[held], held)
    if not args.preview:
        assert records_hash(sets["ood"]) == PREDECESSOR_HASHES["ood"]
    blocked = {r["layout_id"] for k, v in pools.items() if k != held for r in v}
    sets["gen_diagnostic"] = generation_diagnostics(pools[held], sets[held], held)
    sets["diagnostic"] = diagnostic(pools[held], sets[held] + sets["gen_diagnostic"], blocked, held)
    audit(sets, args.preview)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        save_rows(args.out / (name + ".jsonl"), rows)
    stats = {}
    for k in keys:
        v = sets[k]
        gen = [r for r in v if r["task"] == "generate"]
        ver = [r for r in v if r["task"] == "verify"]
        stats[k] = dict(
            task_classes={
                t: dict(Counter(r["difficulty"] for r in v if r["task"] == t))
                for t in ("generate", "verify", "repair")
            },
            generation=summarize(gen),
            generation_pairs=sum("generation_pair_id" in r for r in gen) // 2,
            tasks=Counter(r["task"] for r in v),
            distinct_layouts=len({r["layout_id"] for r in v}),
            edit_operations=Counter(r["edits"][0]["op"] for r in v if r.get("edits")),
            valid_detour_offsets=Counter(
                r["detour"]["offset"] for r in ver if r["execution"]["success"] and r["detour"]
            ),
            surface={
                label: dict(
                    length=Counter(len(r["candidate"]) for r in ver if r["execution"]["success"] == truth),
                    first_two=Counter(
                        " ".join(r["candidate"][:2]) for r in ver if r["execution"]["success"] == truth
                    ),
                )
                for label, truth in [("valid", True), ("invalid", False)]
            },
        )
    manifest = dict(
        protocol=PROTOCOL,
        strata={
            "A": "HV or VH succeeds",
            "B": "both fail; BFS equals Manhattan",
            "C": "BFS exceeds Manhattan",
        },
        seed=SEED,
        revision=REVISION,
        source_url="https://github.com/MohamedAghzal/llms-as-path-planners",
        source_sha256={f: digest(RAW / f) for f in SOURCES + ["executor-point-sg.py"]},
        code_sha256={f: digest(ROOT / f) for f in ("data_build.py", "inventory.py", "grid.py")},
        sha256={k: digest(args.out / (k + ".jsonl")) for k in sets},
        totals={k: len(v) for k, v in sets.items()},
        predecessor_hashes=PREDECESSOR_HASHES,
        preserved_verification_repair={
            k: records_hash([r for r in previous[k] if r["task"] != "generate"])
            for k in keys
            if k != "train"
        },
        inventory=inventory,
        rejection_counts=rejects,
        sample_stats=stats,
        cpu_elapsed_seconds=time.monotonic() - start,
        mode="dev_preview" if args.preview else "release_candidate",
    )
    dump(args.out / "manifest.json", manifest)
    print(json.dumps({"totals": manifest["totals"], "seconds": manifest["cpu_elapsed_seconds"]}))


if __name__ == "__main__":
    main()
