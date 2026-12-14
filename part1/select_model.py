"""Lock the primary model using finished training runs and saved dev predictions."""
import argparse
from datetime import datetime, timezone
from functools import cmp_to_key
import hashlib
import json
from pathlib import Path

from scoring import better, evaluate, read_jsonl, unique_by_id

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ranked(a, b):
    """Compare development scores, then prefer fewer parameters and finally repo name."""
    if better(a, b):
        return -1
    if better(b, a):
        return 1
    left, right = [(r["parameter_count"], r["repo"]) for r in (a,b)]
    return (left > right) - (left < right)


def check_training_run(folder, status, config, protocol, dev_hash, manifest_hash):
    """Check that the model completed the same training budget on the frozen data."""
    assert status["stop_reason"] == "common epoch cap" and (folder / "runtime.json").exists()
    assert status["epoch"] == 30 and status["updates"] == 3750 and status["presentations"] == 120000
    assert [row["epoch"] for row in status["history"]] == list(range(1, 31))
    assert config["epoch_cap"] == 30 and config["patience"] == protocol["legacy_config_patience_value"]
    assert config["protocol"] == protocol["protocol"] == "abc-cross-v1-diag8"
    assert config["data_hashes"]["dev"] == dev_hash
    assert config["data_manifest_sha256"] == manifest_hash


def best_dev_epoch(folder, history, dev):
    """Rescore each epoch on the same questions. An exact tie keeps the earlier epoch."""
    question_ids = unique_by_id(dev).keys()
    best = None
    for epoch_record in history:
        epoch = epoch_record["epoch"]
        path = folder / f"dev_{epoch:02}.jsonl"
        predictions = unique_by_id(read_jsonl(path))
        assert predictions.keys() == question_ids
        texts = [predictions[row["id"]]["prediction"] for row in dev]
        metrics = evaluate(dev, texts)
        assert metrics == epoch_record["metrics"]
        if better(metrics, best):
            best = dict(epoch=epoch, tie_break=metrics["tie_break"], dev_predictions_sha256=digest(path))
    return best


def select(root):
    """Choose one checkpoint per architecture, then rank the three candidates."""
    dev_file = root / "data/dev.jsonl"
    dev = read_jsonl(dev_file)
    assert len(dev) == 200
    dev_hash = digest(dev_file)
    manifest_hash = digest(root / "data/manifest.json")
    protocol_file = root / "fixed_protocol.json"
    protocol = json.loads(protocol_file.read_bytes())
    assert protocol["training_epochs"] == 30 and protocol["early_stopping"] is False

    candidates = []
    for key in ("small", "base", "bart"):
        folder = root / "runs" / key
        status = json.loads((folder / "status.json").read_bytes())
        config = json.loads((folder / "config.json").read_bytes())
        check_training_run(folder, status, config, protocol, dev_hash, manifest_hash)
        best = best_dev_epoch(folder, status["history"], dev)
        assert best["epoch"] == status["best_epoch"]
        checkpoint = folder / f"best_{best['epoch']:02}.pt"
        candidates.append(dict(
            key=key, repo=config["source"]["repo"], parameter_count=config["parameter_count"],
            revision=config["source"]["revision"], checkpoint=checkpoint.relative_to(root).as_posix(),
            checkpoint_sha256=digest(checkpoint), **best,
        ))

    primary = min(candidates, key=cmp_to_key(ranked))
    return dict(
        primary=primary["key"], best_epochs={model["key"]: model["epoch"] for model in candidates},
        models=candidates, dev_sha256=dev_hash, all_dev_epochs_rescored=90,
        fixed_protocol_sha256=digest(protocol_file),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=HERE, type=Path)
    args = parser.parse_args()
    lock = args.root / "selection.json"
    result = select(args.root)
    if lock.exists():
        existing = json.loads(lock.read_bytes())
        assert all(existing[k] == v for k,v in result.items())
    else:
        result["locked_utc"] = datetime.now(timezone.utc).isoformat()
        temp = lock.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(lock)
    print(lock.read_text(encoding="utf-8"))
