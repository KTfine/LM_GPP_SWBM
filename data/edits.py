"""Construct valid detours and control the first error introduced by each edit."""
from collections import defaultdict

from method.grid import DELTAS, execute

BAD_TOKENS = ["jump", "wait", "turn", "back"]
INVERSE = dict(up="down", down="up", left="right", right="left")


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
        dr, dc = DELTAS[step]
        base = [base[0] + dr, base[1] + dc]
        out.append(step)
    loop = out + [INVERSE[a] for a in reversed(out)]
    return route[:pos] + loop + route[pos:], {"offset": pos, "loop": loop}


def apply_edits(route, edits):
    # Offsets point into the unchanged base. An insertion precedes the indexed action.
    result = list(route)
    for edit in sorted(edits, key=lambda edit: edit["offset"], reverse=True):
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
        for token in vocab:
            edits.append(dict(op="insert", offset=i, value=token))
            if i < len(route) and route[i] != token:
                edits.append(dict(op="replace", offset=i, value=token))
        if i < len(route) and wanted != "illegal_action":
            edits.append(dict(op="delete", offset=i))
            if i:
                edits.append(dict(op="truncate", offset=i))
    # Shuffle operation types separately so the many possible insertions do not dominate.
    rng.shuffle(edits)
    groups = defaultdict(list)
    for edit in edits:
        groups[edit["op"]].append(edit)
    ops = list(groups)
    rng.shuffle(ops)
    return [edit for op in ops for edit in groups[op]]


def single_edit(row, route, wanted, rng):
    for edit in proposals(route, rng, wanted):
        candidate = apply_edits(route, [edit])
        if not candidate:
            continue
        result = execute(row, candidate)
        if result["reason"] == wanted:
            return dict(candidate=candidate, edits=[edit], execution=result)
    return None


def double_edit(row, rng):
    """Pick two distinct offsets. Each edit alone and their combination must all fail."""
    route = row["base_route"]
    singles = []
    for edit in proposals(route, rng, None):
        if edit["op"] == "truncate":
            continue
        candidate = apply_edits(route, [edit])
        result = execute(row, candidate)
        if candidate and not result["success"]:
            singles.append(dict(edit=edit, candidate=candidate, execution=result))
    rng.shuffle(singles)
    for first in singles:
        for second in singles:
            if first["edit"]["offset"] == second["edit"]["offset"]:
                continue
            edits = [first["edit"], second["edit"]]
            combined = apply_edits(route, edits)
            # Both changes must matter, and this draft must differ from the regular one.
            if not combined or combined in (row["candidate"], first["candidate"], second["candidate"]):
                continue
            result = execute(row, combined)
            if not result["success"]:
                return dict(candidate=combined, edits=edits, execution=result, single_checks=[first, second])
    return None
