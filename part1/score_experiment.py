"""Reproduce rule results before training, or score locked test predictions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from scoring import baseline, read_jsonl, scored, unique_by_id, write_outputs
from shortcut_audit import audit


HERE = Path(__file__).resolve().parent


def jwrite(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def attach(rows, path):
    preds = unique_by_id(read_jsonl(path))
    if preds.keys() != unique_by_id(rows).keys():
        raise ValueError(f"Output IDs differ from data: {path}")
    return scored(rows, [preds[r["id"]]["prediction"] for r in rows])


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slim(metrics):
    gen, ver, rep = (metrics[t] for t in ("generate", "verify", "repair"))
    return {
        "n": metrics["n"],
        "generate": {k: gen[k] for k in ("success", "feasible", "optimal")},
        "gen_by_class": {k: v["success"] for k, v in gen["by_difficulty"].items()},
        "generate_by_difficulty": gen["by_difficulty"],
        "generate_unpaired": gen["unpaired"],
        "verify_by_difficulty": ver["by_difficulty"],
        "repair_by_difficulty": rep["by_difficulty"],
        "gen_axis_groups": {k: v["success"] for k, v in gen["axis_groups"].items()},
        "gen_both_fixed_fail": gen["both_axis_orders_fail"]["success"],
        "gen_pairs": gen.get("map_pairs"),
        "verify_macro_f1": ver["macro_f1"],
        "verify_accuracy": ver["accuracy"],
        "verify_localization": ver["invalid"]["correct_step"],
        "verify_reason": ver["invalid"]["correct_reason"],
        "verify_by_failure": ver["by_failure"],
        "repair": {k: rep[k] for k in ("success", "feasible", "optimal")},
        "repair_by_failure": {k: v["success"] for k, v in rep["by_failure"].items()},
        "verify_pairs": metrics.get("map_pairs"),
    }


def baseline_split(data, out, split):
    train = [r for r in read_jsonl(data / "train.jsonl") if r["task"] == "verify"]
    rows = read_jsonl(data / f"{split}.jsonl")
    held = [r for r in rows if r["task"] == "verify"]
    if {r["layout_id"] for r in train} & {r["layout_id"] for r in rows}:
        raise ValueError("Overlapping train/evaluation layouts")
    dest = out / "rules" / split
    if held:
        jwrite(dest / "shortcuts.json", audit(train, held))
    summary = {}
    for name in ("direct", "vertical", "one-edit"):
        records = scored(rows, [baseline(r, name) for r in rows])
        summary[name] = slim(write_outputs(dest / name, records))
    return summary


def find_cases(records):
    candidates = {}
    for r in records:
        j = r["judge"]
        if (
            r["task"] == "verify"
            and r["execution"]["reason"] == "obstacle"
            and j["label"] == "invalid"
            and not j["correct_step"]
        ):
            candidates.setdefault("invalid_but_wrong_collision_step", r)
        if r["task"] == "repair" and j["success"]:
            candidates.setdefault("oracle_feedback_repair_success", r)
        if r["task"] == "generate" and r["difficulty"] == "C":
            candidates.setdefault("detour_" + ("success" if j["success"] else "failure"), r)
        if r["task"] == "verify" and not j["correct_label"]:
            candidates.setdefault("incorrect_validity_label", r)
        candidates.setdefault("example_" + r["task"], r)
    return candidates


def transitions(single, multiple):
    by_id = unique_by_id(single)
    tables = {"verify_label": Counter(), "verify_invalid_step": Counter(), "repair_success": Counter()}
    controls = 0
    seen = set()
    for r in multiple:
        base = by_id[r["paired_id"]]
        assert base["id"] not in seen
        seen.add(base["id"])
        for key in ("task", "start", "goal", "layout_id", "reference"):
            assert r[key] == base[key], (r["id"], key)
        if r["task"] == "verify":
            columns = [("verify_label", "correct_label")]
            if r["execution"]["success"]:
                assert base["input"] == r["input"] and base["prediction"] == r["prediction"]
                controls += 1
            else:
                columns.append(("verify_invalid_step", "correct_step"))
        else:
            columns = [("repair_success", "success")]
        for column, flag in columns:
            a, b = (int(item["judge"][flag]) for item in (base, r))
            tables[column][f"{a}->{b}"] += 1
    return {"unchanged_valid_verify": controls, "single_to_double_correctness": tables}


def final(root, out):
    data = root / "data"
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    primary = selection["primary"]
    report = {
        "protocol": "abc-cross-v1-diag8",
        "primary": primary,
        "rules": {},
        "models": {},
        "input_hashes": {},
    }
    for split in ("test", "ood", "diagnostic", "gen_diagnostic"):
        report["rules"][split] = baseline_split(data, out, split)
    for model in selection["best_epochs"]:
        model_splits = ["test", "ood", "diagnostic", "gen_diagnostic"] if model == primary else ["test"]
        all_records = {}
        report["models"][model] = {}
        for split in model_splits:
            source = root / "predictions" / model / f"{split}.jsonl"
            rows = read_jsonl(data / f"{split}.jsonl")
            records = attach(rows, source)
            all_records[split] = records
            report["input_hashes"][f"{model}/{split}"] = {
                "predictions": fingerprint(source),
                "data": fingerprint(data / f"{split}.jsonl"),
            }
            result = write_outputs(out / model / split, records)
            report["models"][model][split] = slim(result)
            if split == "test":
                failed = [r for r in records if r["task"] == "generate" and not r["judge"]["success"]]
                report["models"][model]["failed_draft_reasons"] = Counter(
                    r["judge"]["execution"]["reason"] if r["judge"]["actions"] else "empty_output"
                    for r in failed
                )
                report["models"][model]["failed_draft_unparseable"] = sum(
                    not r["judge"]["parseable"] for r in failed
                )
        if model == primary:
            report["paired"] = transitions(all_records["test"], all_records["ood"])
            jwrite(out / "cases.json", find_cases(all_records["test"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "final"))
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.root / "results"
    tic, cpu = time.perf_counter(), time.process_time()
    if args.stage == "dev":
        summary = baseline_split(args.root / "data", out, "dev")
    else:
        summary = final(args.root, out)
    summary["cpu_accounting"] = {
        "elapsed_seconds": time.perf_counter() - tic,
        "process_cpu_seconds": time.process_time() - cpu,
    }
    jwrite(out / (args.stage + "_summary.json"), summary)
    print(f"Wrote {out}/{args.stage}_summary.json")


if __name__ == "__main__":
    main()
