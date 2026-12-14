"""Verify available original snapshots or lock the common measured pilot budget, on CPU."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from fetch_models import REPOS, REVISIONS

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_sources():
    entries = {}
    expected = read(ROOT / "fixed_protocol.json")["pretrained_weight_sha256"]
    for key in REPOS:
        folder = ROOT / "weights" / key
        spec = read(folder / "source.json")
        assert (spec["repo"], spec["revision"]) == (REPOS[key], REVISIONS[key])
        assert "model.safetensors" in spec["files"]
        for name, meta in spec["files"].items():
            path = folder / name
            assert path.stat().st_size == meta["bytes"] and digest(path) == meta["sha256"], path
        assert spec["files"]["model.safetensors"]["sha256"] == expected[key]
        entries[key] = {"repo": REPOS[key], "revision": REVISIONS[key],
                        "manifest_sha256": digest(folder / "source.json"),
                        "resolved_source": str(folder.resolve()),
                        "safetensors_sha256": spec["files"]["model.safetensors"]["sha256"]}
    return {"sources": entries}


def budget():
    train_rate, decode_rate = {}, {}
    frozen = read(ROOT / "data" / "manifest.json")
    assert frozen["mode"] == "frozen"
    for k in REPOS:
        pilot = ROOT / "pilots" / k
        cfg = read(pilot / "config.json")
        assert cfg["data_manifest_sha256"] == digest(ROOT / "data" / "manifest.json")
        assert read(pilot / "restore_check.json")["identical_all_predictions"]
        assert read(pilot / "runtime.json")["wall_seconds_this_invocation"] > 0
        metric = read(pilot / "status.json")["history"][0]
        train_rate[k], decode_rate[k] = metric["train_per_s"], metric["decode_per_s"]
    epochs = {k: 4000/train_rate[k] + 200/decode_rate[k] for k in REPOS}
    compute = sum(epochs.values()) * 30 / 3600
    # Add a uniform 15 seconds/epoch allowance for serializing large optimizer checkpoints.
    projected = compute + 3*30*15/3600 + 0.10
    return {"epoch_cap": 30, "early_stopping": False, "effective_batch": 32, "optimizer": "AdamW",
            "learning_rate": 0.0002, "decode": "greedy", "max_new_tokens": 64, "seed": 405106,
            "pilot_train_examples_per_s": train_rate, "pilot_decode_examples_per_s": decode_rate,
            "projected_epoch_seconds": epochs, "training_plus_dev_compute_projection_gpu_h": compute,
            "projected_part1_total_gpu_h": projected, "full_project_planning_gpu_h": 20,
            "fixed_protocol_sha256":digest(ROOT/"fixed_protocol.json"),
            "note": "abc-cross-v1-diag8: projection from three pilot runs on this frozen dataset."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sources", "budget"))
    args = parser.parse_args()
    result = verified_sources() if args.mode == "sources" else budget()
    path = ROOT / ("source_check.json" if args.mode == "sources" else "budget_lock.json")
    if path.exists():
        assert all(read(path)[k] == v for k, v in result.items())
    else:
        result["computed_utc"] = datetime.now(timezone.utc).isoformat()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    print(path.read_text(encoding="utf-8"))
