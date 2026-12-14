"""Section 5. Compare model and executor feedback on exactly the same draft."""
from config import OUTPUT
from experiments.files import read_rows, write_rows
from method.grid import execute
from method.prompts import feedback, render
from method.repair import repair_prompt


def rewrite(model, world, draft, diagnosis):
    prompt = repair_prompt(world, draft, diagnosis)
    return model.greedy(prompt) if prompt else draft


def compare(model, world, draft):
    # Commit the self-check branch before supplying any executor feedback.
    prompt = render(dict(world, task="verify", candidate=draft.split()))
    own = model.greedy(prompt)
    self_final = rewrite(model, world, draft, own)
    error = feedback(execute(world, draft.split()))
    greedy = rewrite(model, world, draft, error)
    return dict(model_feedback=own, self_final=self_final, feedback=error, greedy=greedy)


def questions():
    """Generated routes come from the selected model. Edited routes come from the dataset."""
    from experiments.baselines import selected_answers

    for split in ("dev", "test", "ood"):
        rows = read_rows(OUTPUT / "data" / f"{split}.jsonl")
        if split != "ood":
            drafts = selected_answers(split)
            for row in rows:
                if row["task"] == "generate":
                    yield "dev" if split == "dev" else "generated", row, drafts[row["id"]]
        if split != "dev":
            for row in rows:
                if row["task"] != "generate":
                    yield "single" if split == "test" else "double", row, " ".join(row["candidate"])


def run(model):
    records = []
    controls = {}
    for group, row, draft in questions():
        world = {key: row[key] for key in ("start", "goal", "obstacles")}
        # The 32 valid controls are identical in the single and double groups.
        if group == "double" and row["paired_id"] in controls:
            outcomes = controls[row["paired_id"]]
        else:
            outcomes = compare(model, world, draft)
        if group == "single" and outcomes["feedback"] == "valid":
            controls[row["id"]] = outcomes
        records.append(dict(group=group, id=row["id"], world=world, draft=draft, **outcomes))
    write_rows(OUTPUT / "feedback.jsonl", records)
    print(f"Compared feedback on {len(records)} examples.")
