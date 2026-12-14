"""Summarize the saved predictions in paper order. Each function handles one comparison."""
from collections import Counter, defaultdict
import json

from config import BEAM_WIDTH, DATA, MODELS, RULES, WIDE_RULES, WIDE_WIDTH
from data.build import QUOTAS
from experiments.files import read_rows
from experiments.metrics import dev_rank, evaluate, route_scores, verification
from experiments.walks import random_walks
from method.grid import execute, fixed, shortest
from method.prompts import REASONS, parse_diagnosis


def table(title, header, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    lines = [f"## {title}", "", line(header), line(["---"] * len(header))]
    return "\n".join(lines + [line(row) for row in rows])


def triple(counts):
    return " / ".join(str(counts[key]) for key in ("success", "feasible", "optimal"))


def baseline_predictions(folder, choice):
    questions, answers = {}, {}
    for item in read_rows(folder / "predictions.jsonl.gz"):
        split = item["split"]
        if "questions" in item:
            questions[split] = item["questions"]
        elif item["epoch"] == choice["best_epochs"][item["model"]]:
            answers[split, item["model"]] = {a["id"]: a["prediction"] for a in item["answers"]}
    return questions, answers


def decoder_scores(folder, feedback):
    """Tables 1 and 4 share the same drafts. Keep successful generation drafts in every row."""
    searches = {s["id"]: s for s in read_rows(folder / "search.jsonl.gz")}
    counts = defaultdict(Counter)
    for row in feedback:
        group = row["group"]
        if group == "dev" or (group != "generated" and row["feedback"] == "valid"):
            continue
        search = searches[row["id"]]
        world, draft = row["world"], row["draft"]
        distance = len(shortest(world))
        routes = {"draft": draft, "self": row["self_final"], "greedy": row["greedy"]}
        for rule in RULES:
            routes[rule + "1"] = draft if search["prompt"] is None else search["one"][rule]
        for width, rules in [(BEAM_WIDTH, RULES), (WIDE_WIDTH, WIDE_RULES)]:
            for rule in rules:
                key = f"{rule}{width}"
                if search["prompt"] is None:
                    routes[key] = routes[key + "_top"] = draft
                else:
                    beam = search["beams"][key]
                    routes[key + "_top"] = beam["pool"][0]["text"]
                    routes[key] = beam["pool"][beam["selected"] - 1]["text"]
        for method, route in routes.items():
            counts[group, method].update(route_scores(world, route, distance))
    return counts


GROUPS = ("generated", "single", "double")


def main_results(counts):
    width = BEAM_WIDTH
    methods = [
        ("Direct draft", "draft"), ("Self-verification + repair", "self"),
        ("Executor + greedy", "greedy"), ("Plain, top 1", f"plain{width}_top"),
        ("Plain, selected", f"plain{width}"), ("Physical mask", f"physical{width}"),
        ("Mask + grammar", f"both{width}"), ("Mask + grammar + goal EOS", f"goal_eos{width}"),
    ]
    rows = [[label] + [triple(counts[g, key]) for g in GROUPS] for label, key in methods]
    return table("Table 1. Generation and repair",
                 ["Method", "Generation (40)", "Single (96)", "Double (96)"], rows)


def draft_errors(feedback):
    drafts = [r for r in feedback if r["group"] == "generated"]
    failed = [r for r in drafts if r["feedback"] != "valid"]
    accepted = sum(r["model_feedback"] == "valid" for r in failed)
    triggered = [r for r in drafts if parse_diagnosis(r["model_feedback"])[0] == "invalid"]
    repeated = sum(r["draft"] == r["self_final"] for r in triggered)
    copied = sum(r["draft"] == r["greedy"] for r in failed)
    return (f"The model marked {accepted}/{len(failed)} failed drafts as valid. "
            f"Of the {len(triggered)} rewrites triggered by the model, {repeated} repeated the draft. "
            f"After executor feedback, greedy repair repeated {copied}/{len(failed)} failed drafts.")


def failures(questions, answers, key):
    rows = []
    for split in ("test", "ood"):
        counts = defaultdict(Counter)
        for row in questions[split]:
            if row["task"] == "generate":
                continue
            fault = execute(row, row["candidate"])["reason"]
            if fault is None:
                continue
            tally = counts[fault]
            text = answers[split, key][row["id"]]
            if row["task"] == "verify":
                result = verification(row, text)
                tally.update(verify=1, flagged=result["label"] == "invalid",
                             step=result["located"], reason=result["reason"])
            else:
                tally.update(repair=1, solved=execute(row, text.split())["success"])
        for fault in REASONS:
            c = counts[fault]
            rates = [f'{c[m]}/{c["verify"]}' for m in ("flagged", "step", "reason")]
            rows.append([split, fault, *rates, f'{c["solved"]}/{c["repair"]}'])
    return table("Table 2. First failure of the original candidate",
                 ["Split", "Fault", "Flagged", "Step", "Reason", "Repaired"], rows)


def holdout(folder):
    questions = read_rows(DATA / "holdout.jsonl")
    answers = {a["id"]: a for a in read_rows(folder / "holdout.jsonl")}
    rows = []
    for task, method in [("generation", "draft"), ("generation", "greedy"), ("generation", "final"),
                         ("single", "final"), ("double", "final")]:
        counts = defaultdict(Counter)
        for q in questions:
            text = answers[q["id"]][task][method]
            world = q["world"]
            counts[q["group"]].update(route_scores(world, text, len(shortest(world))))
        rows.append([f"{task} / {method}", counts["regular"]["success"], counts["regular"]["optimal"],
                     counts["stress"]["success"], counts["stress"]["optimal"]])
    walks = random_walks(questions)
    rates = []
    for group in ("regular", "stress"):
        for metric in ("success", "optimal"):
            rate = walks[group][metric] / walks[group]["trials"]
            rates.append(f"{rate:.2%}" if rate < 0.001 else f"{rate:.1%}")
    rows.append(["Legal random walks", *rates])
    return table("Table 3. Unseen layouts",
                 ["Task / method", "Regular (80)", "Shortest", "Stress (20)", "Shortest"], rows)


def ablation(counts):
    rows = []
    for rule in RULES:
        keys = [rule + "1", f"{rule}{BEAM_WIDTH}_top", f"{rule}{BEAM_WIDTH}"]
        cells = [" / ".join(str(counts[g, k]["success"]) for k in keys) for g in GROUPS]
        rows.append([rule, *cells])
    for rule in WIDE_RULES:
        rows.append([f"{rule}, {WIDE_WIDTH} selected",
                     *[counts[g, f"{rule}{WIDE_WIDTH}"]["success"] for g in GROUPS]])
    return table("Table 4. Greedy / four-beam top 1 / four-beam selected",
                 ["Constraint", "Generation (40)", "Single (96)", "Double (96)"], rows)


def quotas(questions):
    rows = []
    for split in ("train", "dev", "test"):
        cells = []
        for task in ("generate", "verify", "repair"):
            if split == "train":
                sizes = QUOTAS[split][task]
            else:
                counts = Counter(q["difficulty"] for q in questions[split] if q["task"] == task)
                sizes = [counts[level] for level in "ABC"]
            cells.append(" / ".join(map(str, sizes)))
        rows.append([split, *cells])
    return table("Table 5. Difficulty A / B / C",
                 ["Split", "Generation", "Verification", "Repair"], rows)


def baselines(questions, answers, choice):
    rows = []
    for key in MODELS:
        dev = evaluate(questions["dev"], answers["dev", key])
        test = evaluate(questions["test"], answers["test", key])
        rows.append([MODELS[key][0].split("/")[-1], choice["best_epochs"][key], f"{dev_rank(dev)[0]:.3f}",
                     triple(test["generate"]), f'{test["macro_f1"]:.3f}',
                     f'{test["localized"]}/{test["invalid"]}', f'{test["reason"]}/{test["invalid"]}',
                     triple(test["repair"])])
    for label, horizontal in [("Horizontal first", True), ("Vertical first", False)]:
        counts = Counter()
        for row in questions["test"]:
            if row["task"] == "generate":
                route = " ".join(fixed(row, horizontal))
                counts.update(route_scores(row, route, row["distance"]))
        rows.append([label, "-", "-", triple(counts), "-", "-", "-", "-"])
    return table("Table 6. Baselines at their best development epochs",
                 ["Model", "Epoch", "Dev", "Gen (40)", "F1", "Step", "Reason", "Repair (64)"], rows)


def wall_pairs(folder, questions, answers, key):
    rows = []
    for split in ("diagnostic", "gen_diagnostic"):
        pairs = defaultdict(list)
        for row in questions[split]:
            text = answers[split, key][row["id"]]
            if split == "diagnostic":
                pairs[row["pair_id"]].append(verification(row, text)["correct"])
            else:
                pairs[row["generation_pair_id"]].append(execute(row, text.split())["success"])
        hits = sum(sum(pair) for pair in pairs.values())
        rows.append([split, hits, sum(all(pair) for pair in pairs.values())])
    for transfer in (False, True):
        hits = []
        for pair in read_rows(folder / "wall_pairs.jsonl"):
            if pair["stage"] != "test":
                continue
            for i, output in enumerate(pair["outputs"]):
                world = pair["worlds"][1 - i if transfer else i]
                hits.append(execute(world, output["pool"][0]["text"].split())["success"])
        rows.append(["Top 1 on " + ("other board" if transfer else "own board"), sum(hits), "-"])
    return table("Section 11. Sensitivity to obstacle placement",
                 ["Probe", "Correct (16)", "Both correct (8)"], rows)


def report(folder):
    choice = json.loads((folder / "selection.json").read_bytes())
    questions, answers = baseline_predictions(folder, choice)
    key = choice["primary"]
    feedback = read_rows(folder / "feedback.jsonl")
    counts = decoder_scores(folder, feedback)
    return "\n\n".join([
        "# Experimental results",
        "Route triples in Tables 1 and 6 give reached / feasible / shortest counts. "
        "Feasible routes obey movement rules but may end away from the goal.",
        main_results(counts), draft_errors(feedback),
        "Each repair group contains 64 repair prompts and 32 invalid verification candidates. "
        "The other 32 verification controls are already valid. See Table 6 for verification scores.",
        failures(questions, answers, key),
        "The verification columns use only invalid candidates. The repair column uses only native repair prompts.",
        holdout(folder), ablation(counts), quotas(questions),
        "Training counts come from the sampler quotas. Development and test counts come from the saved questions.",
        baselines(questions, answers, choice), wall_pairs(folder, questions, answers, key),
    ])
