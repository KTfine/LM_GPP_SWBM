"""Export one complete run as portable predictions, scores and training curves."""
import csv
import gzip
import json
from pathlib import Path

from verify_results import summarize

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "part1"
P2 = ROOT / "part2/results"
SEARCH = ROOT / "advanced/results"
GREEDY = ROOT / "advanced/greedy_diag8/results"
OUT = ROOT / "output/results"


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def save_json(name, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    (OUT / name).write_bytes(text.encode())


def save_lines(name, records):
    text = "".join(json.dumps(row, allow_nan=False) + "\n" for row in records)
    data = text.encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    (OUT / name).write_bytes(data)


def export_models():
    selection = read(P1 / "selection.json")
    gate = read(P1 / "acceptance/fixed30_gate.json")
    assert gate["primary"] == selection["primary"] and gate["weight_bytes_checked_here"]
    assert gate["dev_epoch_prediction_tables_replayed"] == 90
    save_json("selection.json", selection)
    with (OUT / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "epoch", "updates", "loss", "dev_score", "generation",
                         "repair", "localization", "macro_f1", "train_seconds", "dev_seconds"])
        for key in selection["best_epochs"]:
            status = read(P1 / "runs" / key / "status.json")
            assert status["epoch"] == 30 and status["updates"] == 3750
            for record in status["history"]:
                metrics = record["metrics"]
                writer.writerow([key, record["epoch"], record["updates"], record["loss"],
                                 *metrics["tie_break"], metrics["verify"]["macro_f1"],
                                 record["train_s"], record["decode_s"]])
    return selection


def model_outputs(selection):
    """Keep row IDs alongside answers so replay can detect changes of order."""
    for split in ("dev", "test", "ood", "gen_diagnostic", "diagnostic"):
        questions = rows(P1 / "data" / (split + ".jsonl"))
        fields = ("id", "task", "difficulty", "start", "goal", "obstacles", "distance",
                  "candidate", "generation_pair_id", "pair_id", "paired_id")
        yield dict(split=split, questions=[{k: row[k] for k in fields if k in row} for row in questions])
        for key, chosen in selection["best_epochs"].items():
            if split != "dev" and split != "test" and key != selection["primary"]:
                continue
            for epoch in range(1, 31) if split == "dev" else [chosen]:
                path = (P1 / "runs" / key / f"dev_{epoch:02}.jsonl" if split == "dev"
                        else P1 / "predictions" / key / (split + ".jsonl"))
                yield dict(split=split, model=key, epoch=epoch, answers=rows(path))


def feedback_rows():
    for group in ("dev", "generated", "single", "double"):
        for row in rows(P2 / (group + ".jsonl")):
            yield dict(group=group, id=row["id"], world=row["world"], draft=row["draft"],
                       model_feedback=row["verifier"]["output"], self_final=row["self"]["final"],
                       feedback=row["symbolic"]["feedback"], greedy=row["symbolic"]["final"])


def candidates(result):
    fields = ("text", "alive", "sequence_score", "return_index", "rank", "termination")
    return dict(selected=result["selected"], pool=[
        {key: candidate[key] for key in fields} for candidate in result["pool"]
    ])


def search_rows():
    for stage in ("dev", "test"):
        one = {r["id"]: r for r in rows(GREEDY / (stage + ".jsonl"))}
        for row in rows(SEARCH / (stage + ".pools.jsonl")):
            item = one.pop(row["id"])
            assert item["group"] == row["group"]
            yield dict(id=row["id"], group=row["group"], prompt=row["prompt"],
                       one={key: value["text"] for key, value in item["arms"].items()},
                       beams={key: candidates(value) for key, value in row["arms"].items()})
        assert not one


def wall_pairs():
    for stage in ("dev", "test"):
        for row in rows(SEARCH / (stage + ".probes.jsonl")):
            yield dict(stage=stage, id=row["id"], worlds=row["worlds"], draft=row["draft"],
                       feedback=row["feedback"], outputs=[candidates(op) for op in row["outputs"]])


def resources(selection):
    """Measured wall seconds on each occupied card. Waiting for the launcher is excluded."""
    stages = {}
    for folder in ("pilots", "runs", "predictions"):
        stages[folder] = sum(read(P1 / folder / k / "runtime.json")["wall_seconds_this_invocation"]
                             for k in selection["best_epochs"])
    for stage in ("dev", "test"):
        stages["feedback_" + stage] = read(P2 / (stage + "_runtime.json"))["seconds"]
        stages["search_" + stage] = read(SEARCH / (stage + ".runtime.json"))["wall_seconds"]
        stages["ablation_" + stage] = read(GREEDY / (stage + ".runtime.json"))["wall_seconds_this_attempt"]
    runtime = read(SEARCH / "test.runtime.json")
    environment = {k: runtime[k] for k in ("gpu", "python", "torch", "transformers", "cuda")}
    return dict(environment=environment, gpu_seconds=stages)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    selection = export_models()
    save_lines("predictions.jsonl.gz", model_outputs(selection))
    save_lines("feedback.jsonl", feedback_rows())
    save_lines("search.jsonl.gz", search_rows())
    save_lines("wall_pairs.jsonl", wall_pairs())
    save_lines("holdout.jsonl", rows(ROOT / "supplementary/predictions.jsonl"))
    save_json("resources.json", resources(selection))
    save_json("summary.json", summarize(OUT))
    print("Verified results written to", OUT)


if __name__ == "__main__":
    main()
