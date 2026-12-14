"""Tables 1 and 4. Change only the constraints, search width and submission rule."""
from config import BEAM_WIDTH, OUTPUT, RULES, WIDE_RULES, WIDE_WIDTH
from experiments.files import read_rows, write_rows
from method.repair import repair, repair_prompt


def compare_decoders(model, row):
    world, draft = row["world"], row["draft"]
    prompt = repair_prompt(world, draft, row["feedback"])
    one, beams = {}, {}
    if prompt is not None:
        for rule in RULES:
            one[rule] = model.greedy(prompt, world, rule)
        for width, rules in [(BEAM_WIDTH, RULES), (WIDE_WIDTH, WIDE_RULES)]:
            for rule in rules:
                result = repair(model, world, draft, rule, width)
                # Retain the whole pool so top-1 and selected share the same search.
                beams[f"{rule}{width}"] = dict(selected=result["rank"], pool=result["pool"])
    return dict(id=row["id"], group=row["group"], prompt=prompt, one=one, beams=beams)


def run(model):
    records = read_rows(OUTPUT / "feedback.jsonl")
    results = []
    for index, row in enumerate(records, 1):
        results.append(compare_decoders(model, row))
        if index % 20 == 0:
            print(f"Decoded {index}/{len(records)}", flush=True)
    write_rows(OUTPUT / "search.jsonl.gz", results)
