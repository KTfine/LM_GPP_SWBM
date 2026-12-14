"""Build the three text tasks from single-goal PPNL boards (Section 3)."""
from collections import Counter, deque
from copy import deepcopy
import os
from pathlib import Path
import random
from urllib.request import urlopen

from config import OUTPUT, SEED
from data.edits import detour, double_edit, single_edit
from data.inventory import PROTOCOL, REVISION, SOURCES, layout_id, load_inventory, pairs, route_facts
from experiments.files import write_rows
from method.grid import execute, shortest
from method.prompts import REASONS, complete

# Table 5. Each triple is the number of examples in difficulty classes A, B and C.
QUOTAS = {
    "train": dict(generate=(600, 300, 300), verify=(1120, 240, 240), repair=(840, 180, 180)),
    "dev": dict(generate=(16, 12, 12), verify=(32, 24, 24), repair=(32, 24, 24)),
    "test": dict(generate=(16, 12, 12), verify=(24, 20, 20), repair=(24, 20, 20)),
}


def source_maps():
    if os.getenv("PPNL_RAW"):
        return Path(os.environ["PPNL_RAW"])
    raw = OUTPUT / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    base = f"https://raw.githubusercontent.com/MohamedAghzal/llms-as-path-planners/{REVISION}"
    folder = "ppnl-spatial-temporal-reasoning/data-synthesis/environments_init_goal_sg"
    for filename in SOURCES:
        path = raw / filename
        if not path.exists():
            with urlopen(f"{base}/{folder}/{filename}", timeout=90) as response:
                path.write_bytes(response.read())
    return raw


def identity(row):
    return row["layout_id"], tuple(row["start"]), tuple(row["goal"])


def reserve_generation(pool, split, quotas, rng):
    """Reserve generation slots before sampling verification and repair maps.

    For dev/test the reserved slots are filled by a second, independent stratified
    draw. Keeping this draw order reproduces the published candidate edits and IDs.
    """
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


def mixed_tasks(pool, split):
    """Half the verification candidates are valid. Every repair candidate has a fault."""
    quotas = QUOTAS[split]
    rng = random.Random(f"abc-cross-v1-{SEED}-{split}-regular")
    rows, used = reserve_generation(pool, split, quotas["generate"], rng)
    demands = []
    bins = {}
    for cls, verify, repair in zip("ABC", quotas["verify"], quotas["repair"]):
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
                update = single_edit(row, route, wanted, rng)
                if not update:
                    bank.append(source)
                    continue
                row.update(update)
                if split != "train" and not double_edit(row, random.Random(str(identity(row)))):
                    bank.append(source)
                    continue
            else:
                row.update(edits=[], candidate=route, execution=execute(row, route))
            counts[task] += 1
            row["id"] = f"abc1-{split}-{task[0]}-{counts[task]:04d}"
            rows.append(complete(row))
            break
        else:
            raise AssertionError((split, cls, task, wanted))
    rng.shuffle(rows)
    return rows


def paired_ood(regular_rows, split):
    """Keep the original boards and valid controls, replacing each fault with two edits."""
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


def sample_generation(pool, mixed, split):
    """Fixed stratified random sample, independent of pair eligibility and earlier draws."""
    preserved = [r for r in mixed if r["task"] != "generate"]
    used = {identity(r) for r in preserved}
    picked = []
    for group, n in zip("ABC", QUOTAS[split]["generate"]):
        choices = [r for r in pool if r["difficulty"] == group and identity(r) not in used]
        rng = random.Random(f"{PROTOCOL}:{SEED}:{split}:ordinary:{group}")
        for candidate in rng.sample(choices, n):
            picked.append(
                complete(
                    dict(candidate, id=f"d8-{split}-g-{len(picked) + 1:04d}", task="generate", split=split)
                )
            )
    # Keep the verification/repair rows and their order exactly in the mixed sample.
    replacement = iter(picked)
    return [next(replacement) if r["task"] == "generate" else r for r in mixed]


def generation_diagnostics(pool, regular, split):
    """Backtrack to find eight pairs without reusing endpoints or layouts."""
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


def verification_diagnostics(pool, regular_rows, blocked_layouts, split):
    """Move a wall onto the same route, flipping its label from valid to invalid."""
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


def build():
    pools = load_inventory(source_maps())
    splits = {}
    for split, pool in pools.items():
        rows = mixed_tasks(pool, split)
        if split != "train":
            rows = sample_generation(pool, rows, split)
        splits[split] = rows

    # Double edits reuse the regular test boards. The paired probes use other boards.
    splits["ood"] = paired_ood(splits["test"], "test")
    for split in ("dev", "test"):
        probes = generation_diagnostics(pools[split], splits[split], split)
        name = "dev_gen_diagnostic" if split == "dev" else "gen_diagnostic"
        splits[name] = probes
    blocked = {r["layout_id"] for split in ("train", "dev") for r in pools[split]}
    splits["diagnostic"] = verification_diagnostics(
        pools["test"], splits["test"] + splits["gen_diagnostic"], blocked, "test"
    )
    for name, rows in splits.items():
        write_rows(OUTPUT / "data" / f"{name}.jsonl", rows)
        print(name, len(rows), dict(Counter(row["task"] for row in rows)))
