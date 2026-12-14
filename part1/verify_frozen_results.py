"""Reconstruct selection and diagnostic contrasts directly from raw model text."""
from collections import Counter, defaultdict
from functools import cmp_to_key
import json
import os
from pathlib import Path
import re

from independent_check import DELTAS, fixed_routes, read, replay, verify_data, verify_predictions


ROOT = Path(__file__).resolve().parent
DIAG = re.compile(r"invalid\s*\|\s*step\s*=\s*([1-9][0-9]*)\s*\|\s*reason\s*=\s*(obstacle|boundary|illegal_action|wrong_goal)")


def load(path):
    return json.loads(Path(path).read_bytes())


EVALUATION_CONTEXT = ("abc-cross-v1-diag8; one 30-epoch trajectory per architecture originated from "
                      "its pretrained weights. Selection uses only the 200 regular development questions. "
                      "The 168 regular test questions and the two 8-pair diagnostics are scored separately.")


def reconstruct(data, source, difficulty=None):
    return score_predictions(data, read(source), difficulty)


def score_predictions(data, raw, difficulty=None):
    """Independently grade an ID-aligned prediction table, in memory or from disk."""
    answers = {r["id"]: r["prediction"] for r in raw}
    assert len(raw) == len(answers) == len(data)
    assert set(answers) == {r["id"] for r in data}
    total, correct, confusion = Counter(), Counter(), Counter()
    generation_pairs, diagnostic_pairs = defaultdict(list), defaultdict(list)
    for row in data:
        if difficulty is not None and row["difficulty"] != difficulty:
            continue
        task = row["task"]
        total[task] += 1
        text = answers[row["id"]].strip()
        if task in ("generate", "repair"):
            tokens = text.split()
            _, why = replay(row, tokens)
            parsed = bool(tokens) and all(a in DELTAS for a in tokens)
            feasible = parsed and why in (None, "wrong_goal")
            ok = feasible and why is None
            correct[task] += ok
            correct[task+"_feasible"] += feasible
            correct[task+"_optimal"] += ok and len(tokens) == row["distance"]
            correct[task+"_parseable"] += parsed
            if task == "repair":
                _, category = replay(row, row["candidate"])
                total[("repair",category)] += 1
                for field,hit in (("success",ok),("feasible",feasible),("optimal",ok and len(tokens)==row["distance"]),("parseable",parsed)):
                    correct[("repair",category,field)] += hit
            if task == "generate":
                h, v = (replay(row, actions)[1] is None for actions in fixed_routes(row))
                axis = {(False,False):"neither",(True,False):"horizontal_only",
                        (False,True):"vertical_only",(True,True):"both"}[h, v]
                manhattan = sum(abs(a-b) for a,b in zip(row["start"], row["goal"]))
                cls = "A" if h or v else ("C" if row["distance"] > manhattan else "B")
                assert cls == row["difficulty"]
                for key in (cls, axis):
                    correct[key] += ok
                    total[key] += 1
                if row.get("generation_pair_id"):
                    generation_pairs[row["generation_pair_id"]].append(ok)
                else:
                    total["unpaired"] += 1
                    correct["unpaired"] += ok
            continue
        step, reason = replay(row, row["candidate"])
        actual = "invalid" if reason else "valid"
        match = DIAG.fullmatch(text)
        label = "invalid" if match else "valid" if text == "valid" else "unparseable"
        confusion[actual,label] += 1
        correct["label"] += label == actual
        if reason:
            total["invalid"] += 1
            total[reason] += 1
            for key, hit in (("step", bool(match and int(match[1]) == step)),
                             ("type", bool(match and match[2] == reason)),
                             ("class", label == "invalid")):
                correct[key] += hit
                correct[reason+"_"+key] += hit
        if row.get("pair_id"):
            diagnostic_pairs[row["pair_id"]].append(label == actual)
    f1s = []
    for label in ("valid","invalid"):
        den = sum(count * ((g == label) + (p == label)) for (g,p),count in confusion.items())
        f1s.append(2 * confusion[label,label] / den if den else 0.0)
    f1 = sum(f1s) / 2
    ranks = None
    if all(total[key] for key in ("generate","invalid","repair")):
        g, loc, r = (correct[num]/total[den] for num,den in (("generate","generate"),("step","invalid"),("repair","repair")))
        ranks = [(g + (f1 + loc)/2 + r)/3, g, r, loc]
    pair_counts = {}
    for kind, pairs in (("generate",generation_pairs),("verify",diagnostic_pairs)):
        if difficulty is not None:
            continue
        assert all(len(vals)==2 for vals in pairs.values())
        pair_counts[kind] = [sum(all(v) for v in pairs.values()), len(pairs),
                             sum(sum(v) for v in pairs.values()), 2*len(pairs)]
    return total, correct, f1, ranks, pair_counts


def compare(a,b):
    for x,y in zip(a,b):
        if abs(x-y) > 1e-12:
            return 1 if x>y else -1
    return 0


def assert_rate(reported, n, den):
    assert (reported["n"],reported["total"]) == (n,den)
    if den:
        assert abs(reported["rate"] - n/den) < 1e-12
    else:
        assert reported["rate"] is None


def task_counts_check(gen,ver,repair,tally):
    total, correct, f1, _, pairs = tally
    for task, result in (("generate",gen),("repair",repair)):
        for field,key in (("success",task),("feasible",task+"_feasible"),("optimal",task+"_optimal"),("parseable",task+"_parseable")):
            assert_rate(result[field], correct[key], total[task])
    for reason,group in repair["by_failure"].items():
        for field in ("success","feasible","optimal","parseable"):
            assert_rate(group[field],correct[("repair",reason,field)],total[("repair",reason)])
    assert abs(ver["macro_f1"]-f1) < 1e-12
    assert_rate(ver["accuracy"],correct["label"],total["verify"])
    for field,key in (("correct_step","step"),("correct_reason","type"),("correct_label","class")):
        assert_rate(ver["invalid"][field],correct[key],total["invalid"])
        for reason,group in ver["by_failure"].items():
            assert_rate(group[field],correct[reason+"_"+key],total[reason])


def metrics_check(reported, data, source):
    tally = reconstruct(data,source)
    total, correct, _, _, pairs = tally
    gen,ver,rep = (reported[k] for k in ("generate","verify","repair"))
    task_counts_check(gen,ver,rep,tally)
    for group in ("both","horizontal_only","vertical_only","neither"):
        assert_rate(gen["axis_groups"][group]["success"],correct[group],total[group])
    assert_rate(gen["unpaired"]["success"], correct["unpaired"], total["unpaired"])
    for cls in "ABC":
        sections = [v["by_difficulty"][cls] for v in (gen,ver,rep)]
        task_counts_check(*sections,reconstruct(data,source,cls))
    for task, values in pairs.items():
        n, den, correct_individual, individuals = values
        if not den:
            continue
        group = gen["map_pairs"] if task=="generate" else reported["map_pairs"]
        assert_rate(group["both_success" if task=="generate" else "both_correct"],n,den)
        assert_rate(group["individual"],correct_individual,individuals)
        if task == "verify":
            assert_rate(group["collision_step"],correct["obstacle_step"],total["obstacle"])


def model_rule_overlap(name,primary):
    per_rule = {}
    model = {r["id"]:r for r in read(Path("results")/name/"test/judged.jsonl")}
    for rule in ("direct","vertical","one-edit"):
        rule_rows = read(Path("results/rules/test")/rule/"judged.jsonl")
        overlap = {t: Counter() for t in ("generate","repair")}
        for r in rule_rows:
            if r["task"] in overlap:
                a = int(model[r["id"]]["judge"]["success"])
                b = int(r["judge"]["success"])
                overlap[r["task"]][f"model={a},rule={b}"] += 1
        per_rule[rule] = overlap
    if name != primary:
        return {"solve_overlap":per_rule}
    pairs = defaultdict(list)
    for r in read(Path("results")/name/"gen_diagnostic/judged.jsonl"):
        pairs[r["generation_pair_id"]].append(r)
    assert len(pairs)==8
    first_steps = Counter()
    for a,b in pairs.values():
        ta,tb = a["prediction"].split(),b["prediction"].split()
        first_steps["pairs"] += 1
        first_steps["distinct_routes"] += ta != tb
        first_steps["distinct_nonempty_first_actions"] += bool(ta and tb and ta[0]!=tb[0])
        first_steps["legal_first_move_on_both_maps"] += all(
            bool(t) and t[0] in row["legal_first_steps"] for row,t in ((a,ta),(b,tb)))
    return {"solve_overlap":per_rule,"generation_pair_behavior":first_steps}


def paired_replay(primary, data):
    """Rebuild the transitions from candidate and prediction strings of both conditions."""
    data_sets = {k: read(data/(k+".jsonl")) for k in ("test","ood")}
    indexed = {r["id"]:r for r in data_sets["test"]}
    preds = {k:{r["id"]:r["prediction"] for r in read(Path("predictions")/primary/(k+".jsonl"))} for k in data_sets}
    tables = {k:Counter() for k in ("verify_label","verify_invalid_step","repair_success")}
    failure_mix = {k:Counter() for k in ("verify","repair")}
    controls = 0
    for pair in data_sets["ood"]:
        base = indexed[pair["paired_id"]]
        assert all(base[k]==pair[k] for k in ("task","layout_id","start","goal","reference","difficulty"))
        flags = defaultdict(list)
        reasons = []
        for split,row in (("test",base),("ood",pair)):
            step,reason = replay(row,row["candidate"])
            reasons.append(reason or "valid")
            answer = preds[split][row["id"]].strip()
            if row["task"]=="repair":
                assert reason
                actions = answer.split()
                ok = bool(actions) and all(t in DELTAS for t in actions) and replay(row,actions)[1] is None
                flags["repair_success"].append(int(ok))
            else:
                match = DIAG.fullmatch(answer)
                ok = bool(match) if reason else answer=="valid"
                flags["verify_label"].append(int(ok))
                if reason:
                    flags["verify_invalid_step"].append(int(bool(match and int(match[1])==step)))
        if reasons[0]=="valid":
            assert reasons[1]=="valid" and base["input"]==pair["input"]
            assert preds["test"][base["id"]]==preds["ood"][pair["id"]]
            controls += 1
        failure_mix[base["task"]]["->".join(reasons)] += 1
        for key,(a,b) in flags.items():
            tables[key][f"{a}->{b}"] += 1
    report = load("results/final_summary.json")["paired"]
    assert report["unchanged_valid_verify"]==controls
    assert report["single_to_double_correctness"]==tables
    return {"unchanged_valid_verify":controls,"single_to_double_correctness":tables,"true_first_failure_changes":failure_mix}


def main():
    os.chdir(ROOT)
    data = Path("data")
    lock = load("selection.json")
    dev = read(data/"dev.jsonl")
    ranks, reports, best_by_model = [], [], {}
    for choice in lock["models"]:
        name = choice["key"]
        run = Path("runs")/name
        history = load(run/"status.json")["history"]
        assert [entry["epoch"] for entry in history] == list(range(1,31)), name
        best_score = best_epoch = None
        for entry in history:
            epoch = entry["epoch"]
            values = reconstruct(dev, run/f"dev_{epoch:02d}.jsonl")[3]
            assert compare(values,entry["metrics"]["tie_break"]) == 0
            if best_score is None or compare(values,best_score)>0:
                best_score,best_epoch = values,epoch
        assert best_epoch == choice["epoch"] == lock["best_epochs"][name]
        assert compare(choice["tie_break"],best_score)==0
        ranks.append((name,best_score,choice["parameter_count"],choice["repo"]))
        best_by_model[name] = {"epochs_checked":len(history),"best":best_epoch,"ranks":best_score}
        splits = ("test","ood","diagnostic","gen_diagnostic") if name==lock["primary"] else ("test",)
        for split in splits:
            folder = Path("results")/name/split
            metrics_check(load(folder/"metrics.json"),read(data/(split+".jsonl")),Path("predictions")/name/(split+".jsonl"))
            recounted = verify_predictions(folder/"judged.jsonl")
            recounted["file"] = (folder/"judged.jsonl").as_posix()
            reports.append(recounted)
    def cmp_model(a,b):
        primary = -compare(a[1],b[1])
        return primary or ((a[2:]>b[2:])-(a[2:]<b[2:]))
    assert sorted(ranks,key=cmp_to_key(cmp_model))[0][0] == lock["primary"]
    rule_tables = 0
    for split in ("dev","test","ood","diagnostic","gen_diagnostic"):
        for rule in ("direct","vertical","one-edit"):
            folder = Path("results/rules")/split/rule
            metrics_check(load(folder/"metrics.json"),read(data/(split+".jsonl")),folder/"judged.jsonl")
            rule_tables += 1
    report = {"data":verify_data(data),"prediction_recounts":reports,"independent_choice":best_by_model,
              "model_rule_overlap":{r[0]:model_rule_overlap(r[0],lock["primary"]) for r in ranks},
              "primary":lock["primary"],"rule_tables_replayed":rule_tables,
              "paired_replay":paired_replay(lock["primary"], data),
              "epoch_cap":30,"independent_selection_used":"development predictions only",
              "evaluation_context":EVALUATION_CONTEXT, "cross_cells_replayed":"task × ABC × first error for validation and repair"}
    out = Path("acceptance/final_recount.json")
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    print(f"Verified {len(reports)} model tables, {rule_tables} rule tables, and every dev ranking in {out}")


if __name__ == "__main__":
    main()
