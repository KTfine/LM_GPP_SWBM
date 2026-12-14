"""Scores shared by model selection and the paper tables."""
from collections import Counter

from method.grid import DELTAS, execute
from method.prompts import parse_diagnosis


def route_scores(world, text, distance):
    actions = text.split()
    outcome = execute(world, actions)
    parsed = bool(actions) and all(word in DELTAS for word in actions)
    success = parsed and outcome["success"]
    return dict(success=success, feasible=parsed and outcome["feasible"],
                optimal=success and len(actions) == distance)


def verification(row, text):
    truth = execute(row, row["candidate"])
    label, step, reason = parse_diagnosis(text)
    gold = "valid" if truth["success"] else "invalid"
    return dict(gold=gold, label=label, fault=truth["reason"], correct=label == gold,
                located=gold == "invalid" and step == truth["step"],
                reason=gold == "invalid" and reason == truth["reason"])


def macro_f1(judgments):
    # A malformed label contributes a false negative to the true class.
    scores = []
    for label in ("valid", "invalid"):
        actual = sum(row["gold"] == label for row in judgments)
        predicted = sum(row["label"] == label for row in judgments)
        hits = sum(row["gold"] == row["label"] == label for row in judgments)
        scores.append(2 * hits / (actual + predicted) if actual + predicted else 0)
    return sum(scores) / len(scores)


def evaluate(questions, answers):
    """Report counts for generation, verification and repair, with a separate denominator for each."""
    generate, repair = Counter(), Counter()
    judgments = []
    for row in questions:
        text = answers[row["id"]]
        if row["task"] == "verify":
            judgments.append(verification(row, text))
        else:
            counts = generate if row["task"] == "generate" else repair
            counts.update(route_scores(row, text, row["distance"]))
            counts["n"] += 1
    return dict(generate=generate, repair=repair, macro_f1=macro_f1(judgments),
                invalid=sum(j["gold"] == "invalid" for j in judgments),
                localized=sum(j["located"] for j in judgments), reason=sum(j["reason"] for j in judgments))


def dev_rank(metrics):
    """Break ties by generation success, repair success and first-error accuracy."""
    generation = metrics["generate"]["success"] / metrics["generate"]["n"]
    repair = metrics["repair"]["success"] / metrics["repair"]["n"]
    location = metrics["localized"] / metrics["invalid"]
    verification_score = (metrics["macro_f1"] + location) / 2
    return (generation + verification_score + repair) / 3, generation, repair, location


def better(rank, previous):
    if previous is None:
        return True
    for new, old in zip(rank, previous, strict=True):
        if abs(new - old) > 1e-12:
            return new > old
    return False
