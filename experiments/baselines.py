"""Use the dev-selected epoch of each model for the test results in Table 6."""
import json

from config import MODELS, OUTPUT
from experiments.files import read_rows, write_rows


def selection():
    return json.loads((OUTPUT / "selection.json").read_bytes())


def selected_answers(split):
    choice = selection()
    key = choice["primary"]
    epoch = choice["best_epochs"][key]
    for table in read_rows(OUTPUT / "predictions.jsonl.gz"):
        if table["split"] == split and table.get("model") == key and table["epoch"] == epoch:
            return {r["id"]: r["prediction"] for r in table["answers"]}
    raise ValueError(f"No {split} predictions for {key}, epoch {epoch}")


def question_table(split, rows):
    fields = ("id", "task", "difficulty", "start", "goal", "obstacles", "distance",
              "candidate", "generation_pair_id", "pair_id", "paired_id")
    return dict(split=split, questions=[{k: row[k] for k in fields if k in row} for row in rows])


def answer_table(split, key, epoch, rows, answers):
    records = [dict(id=row["id"], prediction=text) for row, text in zip(rows, answers, strict=True)]
    return dict(split=split, model=key, epoch=epoch, answers=records)


def run():
    from method.model import GridModel

    choice = selection()
    splits = ("dev", "test", "ood", "gen_diagnostic", "diagnostic")
    questions = {s: read_rows(OUTPUT / "data" / f"{s}.jsonl") for s in splits}
    tables = {s: [question_table(s, rows)] for s, rows in questions.items()}
    for key in MODELS:
        epoch = choice["best_epochs"][key]
        tables["dev"].extend(read_rows(OUTPUT / f"{key}.dev.jsonl.gz"))
        model = GridModel(key, OUTPUT / "checkpoints" / f"{key}.pt")
        known = {}
        for split in splits[1:] if key == choice["primary"] else ["test"]:
            rows = questions[split]
            # Reuse the unchanged controls in the paired double-error split.
            prompts = [row["input"] for row in rows if row["input"] not in known]
            known.update(zip(prompts, model.predict(prompts), strict=True))
            outputs = [known[row["input"]] for row in rows]
            tables[split].append(answer_table(split, key, epoch, rows, outputs))
        del model
    write_rows(OUTPUT / "predictions.jsonl.gz", [t for split in splits for t in tables[split]])
