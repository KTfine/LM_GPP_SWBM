"""Follow one generation example from the paper, including unsuccessful candidates."""
from config import BEAM_WIDTH, DATA
from experiments.files import read_rows
from method.grid import grade, shortest


def example(folder, question_id, rule):
    for row in read_rows(folder / "feedback.jsonl"):
        if row["id"] == question_id:
            searches = read_rows(folder / "search.jsonl.gz")
            search = next(item for item in searches if item["id"] == question_id)
            beam = search["beams"].get(f"{rule}{BEAM_WIDTH}", {})
            return row["world"], dict(row, pool=beam.get("pool", []), rank=beam.get("selected"))
    for item in read_rows(DATA / "holdout.jsonl"):
        if item["id"] == question_id:
            if rule != "goal_eos":
                raise SystemExit("The holdout experiment uses only goal_eos.")
            answers = read_rows(folder / "holdout.jsonl")
            output = next(row for row in answers if row["id"] == question_id)
            return item["world"], output["generation"]
    raise SystemExit(f"Unknown example {question_id}. Try d8-test-g-0011 or stress-C-12.")


def trace(folder, question_id, rule):
    world, result = example(folder, question_id, rule)
    print(question_id, rule, "  S = start, G = goal, # = wall")
    grid = [["."] * 6 for _ in range(6)]
    for r, c in world["obstacles"]:
        grid[r][c] = "#"
    for label, key in [("S", "start"), ("G", "goal")]:
        r, c = world[key]
        grid[r][c] = label
    for line in grid:
        print(" ".join(line))

    def show(label, text):
        score = grade(world, text)
        status = "reached goal" if score["success"] else f'{score["reason"]} at step {score["step"]}'
        print(f'{label}  {text}\n  {status}, {score["length"]} actions, {score["repeats"]} revisits')

    show("Draft", result["draft"])
    if "model_feedback" in result:
        print("Model diagnosis", result["model_feedback"])
        show("Self-repair", result["self_final"])
    print("Executor diagnosis", result["feedback"])
    show("Greedy repair", result["greedy"])
    if result["rank"] is None:
        print("The initial draft reached the goal. No search needed.")
    for candidate in result.get("pool", []):
        if candidate["alive"]:
            label = f'Beam {candidate["rank"]}'
            if candidate["rank"] == result["rank"]:
                label += " (submitted)"
            show(label, candidate["text"])
    show("BFS reference", " ".join(shortest(world)))
