"""CPU-only scoring and baselines for the frozen 6x6 protocol."""
import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
import re

from grid import DELTAS, execute, fixed


REASONS = ("obstacle", "boundary", "illegal_action", "wrong_goal")
ACTIONS = ("up", "down", "left", "right")
DIAGNOSIS = re.compile(r"invalid\s*\|\s*step\s*=\s*([1-9][0-9]*)\s*\|\s*reason\s*=\s*(" + "|".join(REASONS) + ")")
TOL = 1e-12


def rate(num, den):
    return {"n": num, "total": den, "rate": num / den if den else None}


def parse_diagnosis(text):
    text = text.strip()
    if text == "valid":
        return "valid", None, None
    match = DIAGNOSIS.fullmatch(text)
    if match:
        return "invalid", int(match[1]), match[2]
    return "unparseable", None, None


def judge(row, text):
    if row["task"] == "verify":
        label, step, reason = parse_diagnosis(text)
        ex = row["execution"]
        gold = "valid" if ex["success"] else "invalid"
        return {
            "label": label, "step": step, "reason": reason, "gold": gold,
            "correct_label": label == gold,
            "correct_step": gold == "invalid" and label == "invalid" and step == ex["step"],
            "correct_reason": gold == "invalid" and label == "invalid" and reason == ex["reason"],
        }
    tokens = text.strip().split()
    # Empty model output has no route syntax. Other tokens go through the
    # executor so a physical failure before an unknown token keeps its index.
    ex = execute(row, tokens)
    parsed = bool(tokens) and all(token in DELTAS for token in tokens)
    feasible = parsed and ex["feasible"]
    success = feasible and ex["success"]
    return {
        "actions": tokens, "execution": ex, "parseable": parsed,
        "feasible": feasible, "success": success,
        "optimal": success and len(tokens) == row["distance"],
    }


def plan_counts(records):
    return {f: rate(sum(r["judge"][f] for r in records), len(records))
            for f in ("success", "feasible", "optimal", "parseable")}


def repair_counts(records):
    result = plan_counts(records)
    result["by_failure"] = {
        reason: plan_counts([r for r in records if r["execution"]["reason"] == reason])
        for reason in REASONS
    }
    return result


def verification_counts(records):
    conf = Counter((r["judge"]["gold"], r["judge"]["label"]) for r in records)
    f1 = {}
    for label in ("valid", "invalid"):
        tp = conf[label, label]
        fp = sum(n for (gold, pred), n in conf.items() if gold != label and pred == label)
        fn = sum(n for (gold, pred), n in conf.items() if gold == label and pred != label)
        f1[label] = rate(2 * tp, 2 * tp + fp + fn)
    invalid = [r for r in records if r["judge"]["gold"] == "invalid"]
    def invalid_accuracy(items):
        return {f: rate(sum(r["judge"][f] for r in items), len(items))
                for f in ("correct_label", "correct_step", "correct_reason")}
    by_reason = {}
    for reason in REASONS:
        group = [r for r in invalid if r["execution"]["reason"] == reason]
        by_reason[reason] = invalid_accuracy(group)
        by_reason[reason]["predicted_reason"] = dict(Counter(
            r["judge"]["reason"] or r["judge"]["label"] for r in group))
    return {
        "n": len(records),
        "macro_f1": sum(f1[label]["rate"] or 0.0 for label in f1) / 2,
        "class_f1": f1, "confusion": {
            g: {p: conf[g, p] for p in ("valid", "invalid", "unparseable")}
            for g in ("valid", "invalid")
        }, "invalid": invalid_accuracy(invalid), "by_failure": by_reason,
        "accuracy": rate(sum(r["judge"]["correct_label"] for r in records), len(records)),
    }


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["task"]].append(row)
    gen = plan_counts(groups["generate"])
    gen["by_difficulty"] = {
        key: plan_counts([r for r in groups["generate"] if r["difficulty"] == key])
        for key in "ABC"
    }
    axis_groups = {key: [] for key in ("both", "horizontal_only", "vertical_only", "neither")}
    for r in groups["generate"]:
        horizontal, vertical = (execute(r, direct(r, order))["success"] for order in ("horizontal", "vertical"))
        distance = sum(abs(a-b) for a, b in zip(r["start"], r["goal"]))
        if horizontal or vertical:
            difficulty = "A"
            assert r["distance"] == distance, r["id"]
        elif r["distance"] == distance:
            difficulty = "B"
        else:
            assert r["distance"] > distance, r["id"]
            difficulty = "C"
        assert (horizontal, vertical, distance, difficulty) == (
            r["horizontal_first_success"], r["vertical_first_success"], r["manhattan"], r["difficulty"]
        ), r["id"]
        assert r["both_fixed_fail"] == (not horizontal and not vertical), r["id"]
        key = {(True, True): "both", (True, False): "horizontal_only",
               (False, True): "vertical_only", (False, False): "neither"}[horizontal, vertical]
        axis_groups[key].append(r)
    gen["axis_groups"] = {key: plan_counts(group) for key, group in axis_groups.items()}
    gen["both_axis_orders_fail"] = gen["axis_groups"]["neither"]
    gen["unpaired"] = plan_counts([r for r in groups["generate"] if not r.get("generation_pair_id")])
    gen_pairs = defaultdict(list)
    for r in groups["generate"]:
        if r.get("generation_pair_id"):
            gen_pairs[r["generation_pair_id"]].append(r)
    if gen_pairs:
        if any(len(pair) != 2 for pair in gen_pairs.values()):
            raise ValueError("Incomplete generation pair")
        gen["map_pairs"] = {
            "both_success": rate(sum(all(r["judge"]["success"] for r in pair) for pair in gen_pairs.values()), len(gen_pairs)),
            "individual": plan_counts([r for pair in gen_pairs.values() for r in pair])["success"]
        }
    repair = repair_counts(groups["repair"])
    repair["by_difficulty"] = {
        key: repair_counts([r for r in groups["repair"] if r["difficulty"] == key])
        for key in "ABC"
    }
    verify = verification_counts(groups["verify"])
    verify["by_difficulty"] = {
        key: verification_counts([r for r in groups["verify"] if r["difficulty"] == key])
        for key in "ABC"
    }
    sgen, srep = gen["success"]["rate"], repair["success"]["rate"]
    loc = verify["invalid"]["correct_step"]["rate"]
    score = None
    if sgen is not None and srep is not None and loc is not None:
        score = (sgen + (verify["macro_f1"] + loc) / 2 + srep) / 3
    result = {
        "n": len(records), "score": score, "tie_break": [score, sgen, srep, loc],
        "generate": gen, "verify": verify, "repair": repair,
    }
    pairs = defaultdict(list)
    for r in groups["verify"]:
        if r.get("pair_id"):
            pairs[r["pair_id"]].append(r)
    if pairs:
        for key, pair in pairs.items():
            if len(pair) != 2 or {r["judge"]["gold"] for r in pair} != {"valid", "invalid"}:
                raise ValueError(f"Incomplete map pair {key}")
        hits = sum(all(r["judge"]["correct_label"] for r in pair) for pair in pairs.values())
        colliding = [r for pair in pairs.values() for r in pair if r["judge"]["gold"] == "invalid"]
        result["map_pairs"] = {
            "both_correct": rate(hits, len(pairs)),
            "individual": rate(sum(r["judge"]["correct_label"] for pair in pairs.values() for r in pair), 2 * len(pairs)),
            "collision_step": rate(sum(r["judge"]["correct_step"] for r in colliding), len(pairs)),
        }
    return result


def scored(rows, texts):
    if len(rows) != len(texts):
        raise ValueError("Rows and predictions differ in length")
    return [dict(r, prediction=text, judge=judge(r, text)) for r, text in zip(rows, texts)]


def evaluate(rows, texts):
    return summarize(scored(rows, texts))


def better(new_metrics, best_metrics):
    if best_metrics is None:
        return True
    for new, old in zip(new_metrics["tie_break"], best_metrics["tie_break"]):
        if abs(new - old) > TOL:
            return new > old
    return False


def direct(row, order="horizontal"):
    return fixed(row, horizontal_first=order == "horizontal")


def displacement_error(row, tokens):
    delta = [g - s for g, s in zip(row["goal"], row["start"])]
    for token in tokens:
        for i, d in enumerate(DELTAS[token]):
            delta[i] -= d
    return tuple(delta)


def displacement_diagnosis(row):
    tokens = row["candidate"]
    for i, t in enumerate(tokens, 1):
        if t not in DELTAS:
            return f"invalid | step={i} | reason=illegal_action"
    if displacement_error(row, tokens) != (0, 0):
        return f"invalid | step={len(tokens)+1} | reason=wrong_goal"
    return "valid"


def one_edit(row):
    """Pick the first one-edit displacement match, using no map or feedback."""
    tokens = row["candidate"]
    def edits():
        for i in range(len(tokens)):
            for a in ACTIONS:
                if tokens[i] != a:
                    yield tokens[:i] + [a] + tokens[i + 1:]
        for i in range(len(tokens)):
            yield tokens[:i] + tokens[i + 1:]
        for i in range(len(tokens) + 1):
            for a in ACTIONS:
                yield tokens[:i] + [a] + tokens[i:]
    for proposal in edits():
        if all(a in DELTAS for a in proposal) and displacement_error(row, proposal) == (0, 0):
            return proposal
    return tokens


def baseline(row, method):
    if row["task"] == "verify":
        return displacement_diagnosis(row)
    if row["task"] == "repair" and method == "one-edit":
        return " ".join(one_edit(row))
    return " ".join(direct(row, "vertical" if method == "vertical" else "horizontal"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def unique_by_id(rows):
    entries = {row["id"]: row for row in rows}
    if len(entries) != len(rows):
        raise ValueError("Duplicate sample IDs")
    return entries


def write_outputs(out, records):
    out.mkdir(parents=True, exist_ok=True)
    result = summarize(records)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    write_jsonl(out / "judged.jsonl", records)
    failures = []
    for r in records:
        if r["task"] == "generate" and not r["judge"]["success"]:
            j = r["judge"]
            failures.append(dict(r, candidate=j["actions"], execution=j["execution"],
                                 draft_failure=j["execution"]["reason"] if j["actions"] else "empty_output"))
    write_jsonl(out / "failed_drafts.jsonl", failures)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path, nargs="+", help="JSONL with id,prediction, exact ID set")
    group.add_argument("--baseline", choices=("direct", "vertical", "one-edit"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = read_jsonl(args.data)
    data = unique_by_id(rows)
    if args.predictions:
        preds = unique_by_id(list(chain.from_iterable(read_jsonl(f) for f in args.predictions)))
        if data.keys() != preds.keys():
            raise ValueError(f"Missing {data.keys()-preds.keys()}, unexpected {preds.keys()-data.keys()}")
        texts = [preds[r["id"]]["prediction"] for r in rows]
    else:
        texts = [baseline(r, args.baseline) for r in rows]
    result = write_outputs(args.out, scored(rows, texts))
    print(json.dumps({"out": str(args.out), "n": result["n"], "score": result["score"]}))


if __name__ == "__main__":
    main()
