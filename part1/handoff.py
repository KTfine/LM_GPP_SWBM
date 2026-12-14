"""Verify the frozen handoff from the actual server artifacts and publish it atomically."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from pair_inventory import inventory

RUN_ID = "abc-cross-v1-diag8"
ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_bytes_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        pending = Path(out.name)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.chmod(pending, 0o644)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def write_atomic(path, data):
    write_bytes_atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def build():
    """Tie both feedback branches to the selected weights and the same 40 drafts."""
    if os.name != "posix":
        raise RuntimeError("Run on the course server with access to the actual model files")
    data = load(ROOT / "data/manifest.json")
    lock = load(ROOT / "selection.json")
    assert data["mode"] == "frozen" and data["protocol"] == RUN_ID and data["seed"] == 405106
    assert lock["all_dev_epochs_rescored"] == 90
    primary = lock["primary"]
    chosen = next(model for model in lock["models"] if model["key"] == primary)
    weights = ROOT / "weights" / primary
    src = load(weights / "source.json")
    assert chosen["revision"] == src["revision"] and chosen["repo"] == src["repo"]
    artifacts = {}

    def add(name, expected=None):
        name = Path(name).as_posix()
        path = ROOT / name
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise ValueError(f"Hash mismatch: {path}")
        artifacts[name] = {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}
        return str(path)

    for name in (
        "grid.py",
        "inventory.py",
        "data_build.py",
        "independent_check.py",
        "scoring.py",
        "model_run.py",
        "select_model.py",
        "verify_frozen_results.py",
        "score_experiment.py",
        "shortcut_audit.py",
        "fixed30_gate.py",
        "launch.sh",
        "fit_and_evaluate.sh",
        "source_check.json",
        "budget_lock.json",
        "pair_inventory.py",
    ):
        add(name)
    add("fixed_protocol.json", lock["fixed_protocol_sha256"])
    add("selection.json")
    add("data/manifest.json")
    for name, digest in data["source_sha256"].items():
        add(f"raw/{name}", digest)
    splits = {name: add(f"data/{name}.jsonl", digest) for name, digest in data["sha256"].items()}
    preview = load(ROOT / "data_preview/manifest.json")
    assert preview["protocol"] == RUN_ID and preview["sha256"]["dev"] == data["sha256"]["dev"]
    add("data_preview/manifest.json")
    dev_double = add("data_preview/ood.jsonl", preview["sha256"]["ood"])
    dev_diagnostic = add("data_preview/diagnostic.jsonl", preview["sha256"]["diagnostic"])
    dev_gen_diagnostic = add("data_preview/gen_diagnostic.jsonl", preview["sha256"]["gen_diagnostic"])
    assert lock["dev_sha256"] == data["sha256"]["dev"]
    checkpoint = add(chosen["checkpoint"], chosen["checkpoint_sha256"])
    for filename, details in src["files"].items():
        add(f"weights/{primary}/{filename}", details["sha256"])
    add(f"weights/{primary}/source.json")
    summary = load(ROOT / "results/final_summary.json")
    assert summary["primary"] == primary
    if len(lock["models"]) != 3:
        raise ValueError("Missing selected model")
    for selected in lock["models"]:
        key = selected["key"]
        add(f"runs/{key}/dev_{selected['epoch']:02d}.jsonl", selected["dev_predictions_sha256"])
        for dataset in ("test", "ood", "diagnostic", "gen_diagnostic") if key == primary else ("test",):
            proof = summary["input_hashes"][key + "/" + dataset]
            assert proof["data"] == data["sha256"][dataset]
            add(f"predictions/{key}/{dataset}.jsonl", proof["predictions"])
    dev_path = f"runs/{primary}/dev_{chosen['epoch']:02d}.jsonl"
    test_path = f"predictions/{primary}/test.jsonl"
    # Verification and repair examples have provided candidates. Only generation needs a draft.
    drafts = {}
    for split, raw in (("dev", dev_path), ("test", test_path)):
        rows = [json.loads(x) for x in Path(splits[split]).read_bytes().splitlines()]
        pred = [json.loads(x) for x in (ROOT / raw).read_bytes().splitlines()]
        assert len(rows) == len(pred) == len({r["id"] for r in pred})
        assert {r["id"] for r in rows} == {r["id"] for r in pred}
        by_id = {r["id"]: r["prediction"] for r in pred}
        generated = [{"id": r["id"], "prediction": by_id[r["id"]]} for r in rows if r["task"] == "generate"]
        assert len(generated) == 40
        dest = ROOT / "handoff_drafts" / (split + ".jsonl")
        dest.parent.mkdir(exist_ok=True)
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generated).encode()
        if dest.exists():
            assert dest.read_bytes() == encoded
        else:
            write_bytes_atomic(dest, encoded)
        relative = dest.relative_to(ROOT).as_posix()
        drafts[split] = {
            "data": splits[split],
            "predictions": str(ROOT / raw),
            "generation_count": len(generated),
            "generation_only": add(relative),
            "generation_sha256": artifacts[relative]["sha256"],
        }
    for name in (
        "results/final_summary.json",
        "acceptance/final_recount.json",
        "acceptance/fixed30_gate.json",
    ):
        add(name)
    proof = load(ROOT / "acceptance/fixed30_gate.json")
    assert proof["primary"] == primary and proof["weight_bytes_checked_here"]
    assert proof["selection_sha256"] == artifacts["selection.json"]["sha256"]
    assert proof["final_summary_sha256"] == artifacts["results/final_summary.json"]["sha256"]
    aux_name = f"predictions/{primary}/dev_gen_diagnostic.jsonl"
    dev_aux = add(aux_name)
    aux_proof_name = f"predictions/{primary}/dev_gen_diagnostic_provenance.json"
    add(aux_proof_name)
    aux_proof = load(ROOT / aux_proof_name)
    assert aux_proof["checkpoint_sha256"] == chosen["checkpoint_sha256"]
    assert aux_proof["data_sha256"] == preview["sha256"]["gen_diagnostic"]
    assert aux_proof["predictions_sha256"] == artifacts[aux_name]["sha256"]
    assert aux_proof["decoded"] == 16 and aux_proof["locked_utc"] == lock["locked_utc"]
    ids = lambda path: [json.loads(line)["id"] for line in Path(path).read_bytes().splitlines()]
    assert len(set(ids(dev_aux))) == 16 and set(ids(dev_aux)) == set(ids(dev_gen_diagnostic))
    inv = inventory(ROOT)
    return {
        "schema_version": 1,
        "run_tag": RUN_ID,
        "protocol": RUN_ID,
        "stage": "part1",
        "ready": True,
        "inference_ready": True,
        "seed": 405106,
        "run_dir": str(ROOT),
        "source_dir": str(ROOT),
        "primary": primary,
        "best_epoch": chosen["epoch"],
        "selected": chosen,
        "selection_path": str(ROOT / "selection.json"),
        "checkpoint": checkpoint,
        "checkpoint_sha256": chosen["checkpoint_sha256"],
        "checkpoint_format": "Full torch state_dict; load into the specified original seq2seq model",
        "model_dir": str(weights),
        "tokenizer_dir": str(weights),
        "pretrained_revision": src["revision"],
        "data": splits,
        "data_manifest": str(ROOT / "data/manifest.json"),
        "data_sha256": data["sha256"],
        "dev_predictions": str(ROOT / dev_path),
        "test_predictions": str(ROOT / test_path),
        "drafts": drafts,
        "pair_inventory": inv,
        "diagnostics": {
            "generation": {
                "test_data": splits["gen_diagnostic"],
                "dev_data": dev_gen_diagnostic,
                "test_predictions": str(ROOT / f"predictions/{primary}/gen_diagnostic.jsonl"),
                "dev_predictions": dev_aux,
                "questions": 16,
                "pairs": 8,
            },
            "verification": {
                "test_data": splits["diagnostic"],
                "dev_data": dev_diagnostic,
                "test_predictions": str(ROOT / f"predictions/{primary}/diagnostic.jsonl"),
                "questions": 16,
                "pairs": 8,
            },
        },
        "paired": {
            "regular": splits["test"],
            "double": splits["ood"],
            "join": "ood.paired_id == test.id",
            "obstacle_contrast": splits["diagnostic"],
            "generation_pair_field": "generation_pair_id",
            "generation_contrast": splits["gen_diagnostic"],
            "dev_generation_contrast": dev_gen_diagnostic,
            "dev_regular": splits["dev"],
            "dev_double": dev_double,
            "dev_obstacle_contrast": dev_diagnostic,
        },
        "metrics": str(ROOT / "results/final_summary.json"),
        "primary_regular": summary["models"][primary]["test"],
        "gate": str(ROOT / "acceptance/fixed30_gate.json"),
        "artifacts": artifacts,
    }


if __name__ == "__main__":
    write_atomic(ROOT / "handoff.json", build())
