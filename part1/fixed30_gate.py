"""Verify the diag8 freeze, 30-epoch selection, regular tests and separate diagnostic splits."""
import argparse
from datetime import datetime, timezone
from functools import cmp_to_key
import hashlib
import json
import os
from pathlib import Path
import re

from scoring import better, evaluate, read_jsonl, unique_by_id
from score_experiment import slim
from select_model import ranked
from verify_frozen_results import EVALUATION_CONTEXT, main as recount


ROOT = Path(__file__).resolve().parent
SPLITS = {"train":4000, "dev":200, "test":168, "ood":128, "diagnostic":16, "gen_diagnostic":16}
FRESH = {"test":168, "ood":96, "diagnostic":16, "gen_diagnostic":16}


def load(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def hashes():
    manifest = load("data/manifest.json")
    assert manifest["protocol"]=="abc-cross-v1-diag8" and manifest["mode"]=="frozen"
    assert manifest["sha256"].keys()==SPLITS.keys()
    for split,n in SPLITS.items():
        path = Path("data") / f"{split}.jsonl"
        assert digest(path)==manifest["sha256"][split]
        assert len(unique_by_id(read_jsonl(path)))==n
    for name,expected in manifest["source_sha256"].items():
        assert digest(Path("raw")/name)==expected, name
    for path,expected in manifest["acceptance_and_scoring_sha256"].items():
        assert digest(path)==expected, path
    return manifest


def check_lock(choice, lock, manifest, dev, weights):
    key = choice["key"]
    run = Path("runs") / key
    cfg, status = load(run/"config.json"), load(run/"status.json")
    assert cfg["data_hashes"]=={s:manifest["sha256"][s] for s in ("train","dev")}
    assert cfg["epoch_cap"]==30 and cfg["patience"]>30
    assert status["stop_reason"]=="common epoch cap"
    assert (status["epoch"],status["updates"],status["presentations"])==(30,3750,120000)
    assert [h["epoch"] for h in status["history"]] == list(range(1,31))
    assert cfg["source"]["revision"]==choice["revision"] and cfg["source"]["repo"]==choice["repo"]
    assert cfg["parameter_count"]==choice["parameter_count"]
    best = None
    for entry in status["history"]:
        epoch = entry["epoch"]
        devfile = run/f"dev_{epoch:02d}.jsonl"
        answers = unique_by_id(read_jsonl(devfile))
        assert answers.keys()==dev.keys()
        m = evaluate(list(dev.values()),[answers[i]["prediction"] for i in dev])
        assert m==entry["metrics"]
        assert entry["updates"]==125 and entry["presentations"]==4000
        if best is None or better(m,best):
            best = {"epoch":epoch,"tie_break":m["tie_break"],"prediction_sha256":digest(devfile)}
    assert best["epoch"]==status["best_epoch"]==choice["epoch"]==lock["best_epochs"][key]
    assert best["tie_break"]==choice["tie_break"]
    assert best["prediction_sha256"]==choice["dev_predictions_sha256"]
    assert Path(choice["checkpoint"])==run/f'best_{best["epoch"]:02d}.pt'
    if weights:
        assert digest(choice["checkpoint"])==choice["checkpoint_sha256"]
    return best


def heldout_join(key, split, summary):
    raw_path = Path("predictions")/key/(split+".jsonl")
    data_path = Path("data")/(split+".jsonl")
    raw = unique_by_id(read_jsonl(raw_path))
    data = unique_by_id(read_jsonl(data_path))
    result = Path("results")/key/split
    judged = unique_by_id(read_jsonl(result/"judged.jsonl"))
    assert raw.keys()==data.keys()==judged.keys()
    assert summary["input_hashes"][key+"/"+split]=={"predictions":digest(raw_path),"data":digest(data_path)}
    assert summary["models"][key][split] == slim(load(result/"metrics.json"))
    for i,row in judged.items():
        assert all(row[k]==v for k,v in data[i].items()) and row["prediction"]==raw[i]["prediction"]
    drafts = unique_by_id(read_jsonl(result/"failed_drafts.jsonl"))
    failed = {i for i,r in judged.items() if r["task"]=="generate" and not r["judge"]["success"]}
    assert drafts.keys()==failed
    for i,r in drafts.items():
        assert r["prediction"]==raw[i]["prediction"] and r["execution"]==judged[i]["judge"]["execution"]
    return {"questions":len(raw),"new_decodes":FRESH[split],"failed_generation_drafts":len(failed),
            "predictions_sha256":digest(raw_path)}


def inference_evidence(key, splits, locked):
    logs = sorted(Path("logs").glob(f"infer_{key}_*.log"))
    successes = []
    for log in logs:
        txt = log.read_text(encoding="utf-8")
        if "EXIT 0" in txt and "new_decodes" in txt:
            successes.append((log,txt))
    assert successes, key
    log,txt = successes[-1]
    start = datetime.strptime(log.stem.split("_")[-1],"%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    assert start.timestamp()+1 >= locked.timestamp(), (key,start,locked)
    parsed = [(split,int(n),int(fresh)) for split,n,fresh in re.findall(
        r"^(test|ood|diagnostic|gen_diagnostic) (\d+) new_decodes (\d+)\b",txt,flags=re.MULTILINE)]
    assert parsed==[(s,SPLITS[s],FRESH[s]) for s in splits], (key,parsed)
    runtime = load(Path("predictions")/key/"runtime.json")
    assert runtime["wall_seconds_this_invocation"]>0 and runtime["peak_allocated_mib"]>0
    return {"launcher_log":log.as_posix(),"started_utc_to_second":start.isoformat(),
            "launcher_log_sha256":digest(log),"output_splits":splits}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-weights",action="store_true",help="Additionally rehash all three selected weight files")
    args = ap.parse_args()
    os.chdir(ROOT)
    manifest = hashes()
    protocol, lock = load("fixed_protocol.json"),load("selection.json")
    assert protocol["protocol"]==manifest["protocol"]=="abc-cross-v1-diag8"
    assert protocol["training_epochs"]==30 and protocol["early_stopping"] is False
    assert lock["fixed_protocol_sha256"]==digest("fixed_protocol.json")
    assert lock["all_dev_epochs_rescored"]==90 and lock["dev_sha256"]==manifest["sha256"]["dev"]
    dev = unique_by_id(read_jsonl("data/dev.jsonl"))
    assert len(lock["models"])==3 and {c["key"] for c in lock["models"]}=={"small","base","bart"}
    best = {c["key"]:check_lock(c,lock,manifest,dev,args.check_weights) for c in lock["models"]}
    order = [c["key"] for c in sorted(lock["models"],key=cmp_to_key(ranked))]
    assert order[0]==lock["primary"]
    locked = datetime.fromisoformat(lock["locked_utc"])
    assert locked.tzinfo is not None and locked>datetime.fromisoformat(manifest["frozen_utc"])
    # This independently re-executes the predictions, counts subgroups, and selects each epoch.
    recount()
    recounted = load("acceptance/final_recount.json")
    assert recounted["primary"]==order[0] and recounted["rule_tables_replayed"]==15
    assert all(r["epochs_checked"]==30 for r in recounted["independent_choice"].values())
    summary = load("results/final_summary.json")
    assert summary["protocol"]=="abc-cross-v1-diag8" and summary["primary"]==order[0]
    dev_summary = load("results/dev_summary.json")
    for split in ("dev","test","ood","diagnostic","gen_diagnostic"):
        entries = dev_summary if split == "dev" else summary["rules"][split]
        for rule in ("direct","vertical","one-edit"):
            assert entries[rule] == slim(load(Path("results/rules")/split/rule/"metrics.json"))
    logs, heldout = {}, {}
    for key in best:
        splits = ["test","ood","diagnostic","gen_diagnostic"] if key==order[0] else ["test"]
        logs[key] = inference_evidence(key,splits,locked)
        heldout[key] = {s:heldout_join(key,s,summary) for s in splits}
    assert summary["paired"]["unchanged_valid_verify"]==32
    out={"protocol":"fixed 30 epochs; best development epoch per model",
         "heldout_context":EVALUATION_CONTEXT,
         "frozen_data_sha256":manifest["sha256"],"dev_epoch_prediction_tables_replayed":90,
         "ranked_models":order,"primary":order[0],"best":best,"new_lock_utc":lock["locked_utc"],
         "weight_bytes_checked_here":args.check_weights,
         "inference_evidence":logs,"tests":heldout,"rule_tables_replayed":15,
         "selection_sha256":digest("selection.json"),"final_summary_sha256":digest("results/final_summary.json"),
         "independent_recount_sha256":digest("acceptance/final_recount.json")}
    path = Path("acceptance/fixed30_gate.json")
    path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8",newline="\n")
    print(f'Verified {order[0]}, 90 development tables, six model evaluations, fifteen rule tables; {path}.')


if __name__ == "__main__":
    main()
