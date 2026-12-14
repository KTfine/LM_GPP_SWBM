"""Table 3. Use the same frozen weights on 100 previously unseen layouts."""
from config import DATA, OUTPUT
from experiments.files import read_rows, write_rows
from method.prompts import render
from method.repair import repair


def compare(model, world, draft):
    result = repair(model, world, draft)
    output = dict(draft=draft, feedback=result["feedback"])
    if result["prompt"] is None:
        return dict(output, greedy=draft, final=draft, rank=None)
    pool = [{key: c[key] for key in ("text", "alive", "termination", "rank")} for c in result["pool"]]
    return dict(output, greedy=model.greedy(result["prompt"]), pool=pool,
                final=result["final"], rank=result["rank"])


def run(model):
    records = []
    for item in read_rows(DATA / "holdout.jsonl"):
        world = item["world"]
        draft = model.greedy(render(dict(world, task="generate")))
        records.append(dict(
            id=item["id"],
            generation=compare(model, world, draft),
            single=compare(model, world, item["single"]),
            double=compare(model, world, item["double"]),
        ))
        if len(records) % 10 == 0:
            print(f"Finished {len(records)} maps", flush=True)
    write_rows(OUTPUT / "holdout.jsonl", records)
