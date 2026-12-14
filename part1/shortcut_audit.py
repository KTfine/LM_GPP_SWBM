"""Fit trivial verification-label lookups on train, then evaluate once per split."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scoring import read_jsonl


OPPOSITE = {"up": "down", "down": "up", "right": "left", "left": "right"}


def features(row):
    tokens = row["candidate"]
    manhattan = sum(abs(s - g) for s, g in zip(row["start"], row["goal"]))
    return {
        "length": len(tokens),
        "first_action": tuple(tokens[:1]),
        "first_two": tuple(tokens[:2]),
        "length_and_prefix": (len(tokens), *tokens[:2]),
        "immediate_inverse_at_prefix": (len(tokens) > 1 and OPPOSITE.get(tokens[0]) == tokens[1]),
        "length_minus_manhattan": len(tokens) - manhattan,
    }


def fit(rows):
    counters = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        for name, value in features(row).items():
            counters[name][value][row["execution"]["success"]] += 1
    return counters


def describe(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["execution"]["success"]:
            group = "valid_shortest" if len(r["candidate"]) == r["distance"] else "valid_detour"
        else:
            group = "invalid_" + r["execution"]["reason"]
        groups[group].append(r)
    report = {}
    for name, members in groups.items():
        lens = Counter(len(r["candidate"]) for r in members)
        prefixes = Counter(" ".join(r["candidate"][:2]) for r in members)
        positions = Counter()
        for r in members:
            inverse = next(
                (
                    i + 1
                    for i, (a, b) in enumerate(zip(r["candidate"], r["candidate"][1:]))
                    if OPPOSITE.get(a) == b
                ),
                None,
            )
            positions[str(inverse)] += 1
        report[name] = {
            "n": len(members),
            "length_histogram": dict(lens),
            "mean_length": sum(length * count for length, count in lens.items()) / len(members),
            "prefix_histogram": dict(prefixes),
            "first_inverse_pair_start_histogram": dict(positions),
        }
    return report


def audit(train, held):
    counters = fit(train)
    # Binary only, no diagnosis. Break exact ties and unseen keys with train
    # prevalence, preferring valid when the train classes are equally frequent.
    majority_valid = 2 * sum(r["execution"]["success"] for r in train) >= len(train)
    scores = {}
    for name, values in counters.items():
        matrix = Counter()
        unseen = 0
        for r in held:
            counts = values.get(features(r)[name], Counter())
            unseen += sum(counts.values()) == 0
            pred = majority_valid if counts[True] == counts[False] else counts[True] > counts[False]
            matrix[r["execution"]["success"], pred] += 1
        f1s = []
        for label in (True, False):
            tp = matrix[label, label]
            denom = 2 * tp + matrix[not label, label] + matrix[label, not label]
            f1s.append(2 * tp / denom if denom else 0)
        scores[name] = {
            "correct": matrix[True, True] + matrix[False, False],
            "n": len(held),
            "macro_f1": sum(f1s) / 2,
            "unseen_keys": unseen,
            "valid_as_invalid": matrix[True, False],
            "invalid_as_valid": matrix[False, True],
        }
    return {
        "n_train": len(train),
        "n_held": len(held),
        "train_label_lookup": scores,
        "train_composition": describe(train),
        "held_composition": describe(held),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--held", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train, held = (
        [r for r in read_jsonl(path) if r["task"] == "verify"] for path in (args.train, args.held)
    )
    if {r["layout_id"] for r in train} & {r["layout_id"] for r in held}:
        raise ValueError("Overlapping layouts")
    result = audit(train, held)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["train_label_lookup"]))


if __name__ == "__main__":
    main()
