"""Replay the released experiment on CPU using only Python's standard library."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "part1"), str(ROOT / "supplementary")]
from verify_frozen_results import DIAG, compare, score_predictions
from map_audit import grade, shortest
from score import score_task

MODELS = ("small", "base", "bart")
SPLITS = {"dev": 200, "test": 168, "ood": 128, "diagnostic": 16, "gen_diagnostic": 16}
ARMS = {"plain4", "physical4", "grammar4", "both4", "goal_eos4", "plain16", "physical16"}


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        return [json.loads(line) for line in stream]


def read_predictions(folder):
    questions, outputs = {}, {}
    for table in lines(folder / "predictions.jsonl.gz"):
        split = table["split"]
        if "questions" in table:
            assert split not in questions
            questions[split] = table["questions"]
            for row in table["questions"]:
                assert len(shortest(row)) == row["distance"]
        else:
            key = split, table["model"], table["epoch"]
            assert key not in outputs
            outputs[key] = table["answers"]
    assert {key: len(rows) for key, rows in questions.items()} == SPLITS
    assert len(outputs) == 96
    return questions, outputs


def choose_epoch(key, questions, outputs, curve):
    """Use all 30 dev tables. Keep the earlier epoch on an exact tie."""
    best = None
    for epoch in range(1, 31):
        answers = outputs["dev", key, epoch]
        _, _, f1, rank, _ = score_predictions(questions["dev"], answers)
        record = curve[key, epoch]
        assert int(record["updates"]) == 125 and math.isfinite(float(record["loss"]))
        expected = [float(record[name]) for name in ("dev_score", "generation", "repair", "localization")]
        assert compare(rank, expected) == 0 and math.isclose(f1, float(record["macro_f1"]))
        if best is None or compare(rank, best[0]) > 0:
            best = rank, epoch
    return best


def verify_models(folder, questions, outputs):
    selection = json.loads((folder / "selection.json").read_bytes())
    with (folder / "training.csv").open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    curve = {(row["model"], int(row["epoch"])): row for row in records}
    assert len(curve) == len(records) == 90
    models = {choice["key"]: choice for choice in selection["models"]}
    assert set(models) == set(MODELS)
    primary = None
    summary = {}
    for key in MODELS:
        choice = models[key]
        rank, epoch = choose_epoch(key, questions, outputs, curve)
        assert choice["epoch"] == selection["best_epochs"][key] == epoch
        assert compare(rank, choice["tie_break"]) == 0
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in outputs["dev", key, epoch])
        assert hashlib.sha256(payload.encode()).hexdigest() == choice["dev_predictions_sha256"]
        tie = choice["parameter_count"], choice["repo"]
        order = 1 if primary is None else compare(rank, best_rank)
        if order > 0 or (order == 0 and tie < best_tie):
            primary, best_rank, best_tie = key, rank, tie
        totals, correct, f1, _, _ = score_predictions(questions["test"], outputs["test", key, epoch])
        assert [totals[t] for t in ("generate", "verify", "invalid", "repair")] == [40, 64, 32, 64]
        summary[key] = dict(epoch=epoch, dev_score=rank[0], generation=correct["generate"],
                            macro_f1=f1, localized=correct["step"], repair=correct["repair"])
    assert primary == selection["primary"]
    epoch = summary[primary]["epoch"]
    diagnostic = {}
    for split in ("ood", "gen_diagnostic", "diagnostic"):
        _, hits, _, _, pairs = score_predictions(questions[split], outputs[split, primary, epoch])
        diagnostic[split] = dict(generated=hits["generate"], verified=hits["label"],
                                 repaired=hits["repair"], pair_counts=pairs)
    return dict(primary=primary, models=summary, diagnostics=diagnostic)


def verify_drafts(folder, questions, outputs, model, epoch):
    """Join each initial route to its source. Verify the feedback before checking repairs."""
    source = {}
    for split in ("dev", "test", "ood"):
        answers = {r["id"]: r["prediction"] for r in outputs[split, model, epoch]}
        for row in questions[split]:
            if split == "dev" and row["task"] != "generate":
                continue
            draft = answers[row["id"]] if row["task"] == "generate" else " ".join(row["candidate"])
            source[row["id"]] = row, draft
    items = lines(folder / "feedback.jsonl")
    assert len(items) == len(source) == 336
    for item in items:
        row, draft = source.pop(item["id"])
        world = item["world"]
        assert world == {name: row[name] for name in ("start", "goal", "obstacles")}
        assert draft == item["draft"]
        actual = grade(world, draft)
        if actual["success"]:
            assert item["feedback"] == "valid" and item["greedy"] == draft
        else:
            assert item["feedback"] == f'invalid | step={actual["step"]} | reason={actual["reason"]}'
        if not DIAG.fullmatch(item["model_feedback"].strip()):
            assert item["self_final"] == draft
    return {item["id"]: item for item in items}


def choose_route(world, result):
    """Independently execute the ranked candidates. Fall back to the first if none works."""
    pool = result["pool"]
    live = [c for c in pool if c["alive"]]
    assert live and pool[:len(live)] == sorted(live, key=lambda c: (-c["sequence_score"], c["return_index"]))
    assert [c["rank"] for c in pool] == list(range(1, len(pool) + 1))
    first = next((c for c in live if grade(world, c["text"])["success"]), live[0])
    assert first["rank"] == result["selected"]
    return live[0]["text"], first["text"]


def routes(item, search):
    world = item["world"]
    draft = item["draft"]
    result = dict(direct=draft, self=item["self_final"], greedy=item["greedy"])
    repair = not grade(world, draft)["success"]
    assert (search["prompt"] is not None) == repair
    assert set(search["beams"]) == (ARMS if repair else set())
    assert set(search["one"]) == ({arm[:-1] for arm in ARMS if arm.endswith("4")} if repair else set())
    for arm in sorted(ARMS):
        top = selected = draft
        if repair:
            beam = search["beams"][arm]
            assert len(beam["pool"]) == (4 if arm.endswith("4") else 16)
            top, selected = choose_route(world, beam)
        result[arm + "_top"] = top
        result[arm] = selected
        if arm.endswith("4"):
            key = arm[:-1]
            result["one_" + key] = search["one"].get(key, draft)
    assert result["one_plain"] == item["greedy"]
    return result


def verify_search(folder, items):
    successes, optimal = defaultdict(Counter), defaultdict(Counter)
    count = Counter()
    for search in lines(folder / "search.jsonl.gz"):
        item = items.pop(search["id"])
        group = item["group"]
        assert group == search["group"]
        submissions = routes(item, search)
        if group in ("single", "double") and item["feedback"] == "valid":
            group += "_controls"
        count[group] += 1
        distance = len(shortest(item["world"]))
        for name, route in submissions.items():
            outcome = grade(item["world"], route)
            successes[group][name] += outcome["success"]
            optimal[group][name] += outcome["success"] and outcome["length"] == distance
    assert not items
    assert count == dict(dev=40, generated=40, single=96, double=96, single_controls=32, double_controls=32)
    return {name: dict(n=n, success=successes[name], shortest=optimal[name]) for name, n in count.items()}


def verify_pairs(folder):
    pairs, solved = Counter(), Counter()
    for row in lines(folder / "wall_pairs.jsonl"):
        left, right = row["worlds"]
        assert left["start"] == right["start"] and left["goal"] == right["goal"]
        assert left["obstacles"] != right["obstacles"]
        both = True
        for world, candidates in zip(row["worlds"], row["outputs"], strict=True):
            _, route = choose_route(world, candidates)
            both &= grade(world, route)["success"]
        pairs[row["stage"]] += 1
        solved[row["stage"]] += both
    assert pairs == dict(dev=8, test=8)
    return {key: dict(n=pairs[key], both=solved[key]) for key in pairs}


def verify_holdout(folder):
    groups = defaultdict(Counter)
    questions = lines(ROOT / "supplementary/questions.jsonl")
    assert len(questions) == 100
    for question, answer in zip(questions, lines(folder / "holdout.jsonl"), strict=True):
        assert question["id"] == answer["id"]
        distance = len(shortest(question["world"]))
        for task in ("generation", "single", "double"):
            scores = score_task(question, task, answer[task], distance)
            group = groups[question["group"] + "/" + task]
            group["n"] += 1
            for method, result in scores.items():
                group[method] += result["success"]
                group[method + "_shortest"] += result["extra"] == 0
    return dict(groups)


def summarize(folder):
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks remain enabled.")
    questions, outputs = read_predictions(folder)
    models = verify_models(folder, questions, outputs)
    model = models["primary"]
    items = verify_drafts(folder, questions, outputs, model, models["models"][model]["epoch"])
    return dict(**models, search=verify_search(folder, items),
                wall_pairs=verify_pairs(folder), holdout=verify_holdout(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    folder = parser.parse_args().results
    summary = summarize(folder)
    assert summary == json.loads((folder / "summary.json").read_bytes()), "Summary differs from replay"
    model = summary["primary"]
    print(f"90 dev tables and 664 formal predictions verified. Selected {model}, epoch {summary['models'][model]['epoch']}.")
    for group in ("generated", "single", "double"):
        scores = summary["search"][group]
        print(group, scores["n"], {k: scores["success"][k] for k in ("direct", "greedy", "plain4", "goal_eos4")})
    for group in ("regular", "stress"):
        scores = summary["holdout"][group + "/generation"]
        print(group, f"{scores['final']}/{scores['n']} successful, {scores['final_shortest']} shortest")


if __name__ == "__main__":
    main()
