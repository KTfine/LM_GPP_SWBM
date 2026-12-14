"""Section 11. Hold the draft and first-error feedback fixed while the walls change."""
from collections import defaultdict

from config import OUTPUT
from experiments.baselines import selected_answers
from experiments.files import read_rows, write_rows
from method.grid import execute, fixed
from method.prompts import feedback
from method.repair import repair


def shared_draft(worlds, drafts, number):
    for draft in drafts:
        errors = [feedback(execute(world, draft.split())) for world in worlds]
        if errors[0] == errors[1] != "valid":
            return draft
    # "wait" is outside the vocabulary, giving both maps the same step-1 error.
    directions = fixed(worlds[0], horizontal_first=number % 2 == 1)
    return " ".join(["wait", *directions])


def probes(model, stage):
    name = "dev_gen_diagnostic" if stage == "dev" else "gen_diagnostic"
    rows = read_rows(OUTPUT / "data" / (name + ".jsonl"))
    if stage == "dev":
        outputs = model.predict([row["input"] for row in rows])
        answers = {row["id"]: text for row, text in zip(rows, outputs, strict=True)}
    else:
        answers = selected_answers(name)

    groups = defaultdict(list)
    for row in rows:
        groups[row["generation_pair_id"]].append(row)
    for number, pair_id in enumerate(sorted(groups), 1):
        pair = sorted(groups[pair_id], key=lambda row: row["id"])
        worlds = [{k: row[k] for k in ("start", "goal", "obstacles")} for row in pair]
        draft = shared_draft(worlds, [answers[row["id"]] for row in pair], number)
        repairs = [repair(model, world, draft, rule="plain") for world in worlds]
        pools = [dict(selected=item["rank"], pool=item["pool"]) for item in repairs]
        yield dict(stage=stage, id=pair_id, worlds=worlds, draft=draft,
                   feedback=repairs[0]["feedback"], outputs=pools)


def run(model):
    rows = [item for stage in ("dev", "test") for item in probes(model, stage)]
    write_rows(OUTPUT / "wall_pairs.jsonl", rows)
