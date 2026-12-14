"""Bind the one-round comparison to a verified abc-cross-v1-diag8 Part 1 release."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = "abc-cross-v1-diag8"
SEED = 405106


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    records = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    assert len(records) == len({r["id"] for r in records}), path
    return records


def template_key(r):
    return r["layout_id"], tuple(r["start"]), tuple(r["goal"])


def bind_ordinary(archive, files, ready, hashes, split):
    proof = ready["drafts"][split]
    data = rows(archive / files[split])
    preds = {r["id"]: r["prediction"] for r in rows(archive / files[split + "_predictions"])}
    assert {r["id"] for r in data} == preds.keys()
    gen = [r for r in data if r["task"] == "generate"]
    assert all("generation_pair_id" not in r for r in gen), split
    assert len(gen) == proof["generation_count"] == 40
    classes = Counter(r["difficulty"] for r in gen)
    assert classes == {"A": 16, "B": 12, "C": 12}
    ids = [r["id"] for r in gen]
    rel = files[split + "_generation_only"]
    subset = {r["id"]: r["prediction"] for r in rows(archive / rel)}
    assert subset == {k: preds[k] for k in ids}
    assert hashes[rel] == proof["generation_sha256"]
    assert Path(proof["data"]).resolve() == (archive / files[split]).resolve()
    assert Path(proof["predictions"]).resolve() == (archive / files[split + "_predictions"]).resolve()
    return dict(count=len(gen), ids=ids, by_difficulty=dict(classes), sha256=hashes[rel])


def bind_external(archive, files, hashes):
    regular = rows(archive / files["test"])
    assert Counter(r["task"] for r in regular) == {"generate": 40, "verify": 64, "repair": 64}
    seen_ids = {r["id"] for r in regular}
    seen_templates = {template_key(r) for r in regular}
    assert len(seen_templates) == len(regular)
    result = {}
    for role, task, field in [
        ("gen_diagnostic", "generate", "generation_pair_id"),
        ("diagnostic", "verify", "pair_id"),
    ]:
        data = rows(archive / files[role])
        ids = [r["id"] for r in data]
        templates = {template_key(r) for r in data}
        assert len(data) == len(templates) == 16
        assert seen_ids.isdisjoint(ids) and seen_templates.isdisjoint(templates), role
        seen_ids.update(ids)
        seen_templates.update(templates)
        groups = defaultdict(list)
        for r in data:
            assert r["task"] == task
            groups[r[field]].append(r)
        assert len(groups) == 8
        for a, b in groups.values():
            assert a["start"] == b["start"] and a["goal"] == b["goal"] and a["layout_id"] != b["layout_id"]
            if task == "generate":
                assert a["legal_first_steps"] and b["legal_first_steps"]
                assert set(a["legal_first_steps"]).isdisjoint(b["legal_first_steps"])
            else:
                oa, ob = set(map(tuple, a["obstacles"])), set(map(tuple, b["obstacles"]))
                assert a["candidate"] == b["candidate"] and len(oa - ob) == len(ob - oa) == 1
                assert {r["execution"]["reason"] for r in (a, b)} == {None, "obstacle"}
        result[role] = dict(
            count=len(data),
            ids=ids,
            pair_count=len(groups),
            sha256=hashes[files[role]],
            pairs={k: [r["id"] for r in group] for k, group in groups.items()},
        )
    assert len(seen_ids) == len(seen_templates) == 200
    return result


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def bind(ready_path, dest):
    # Bind the model, splits and initial drafts to a single immutable handoff.
    payload = ready_path.read_bytes()
    ready = json.loads(payload)
    assert ready["run_tag"] == TAG and ready["seed"] == SEED and ready["inference_ready"] is True
    key, epoch = ready["primary"], int(ready["best_epoch"])
    ckpt = Path(ready["checkpoint"]).resolve(strict=True)
    archive = Path(ready["run_dir"]).resolve(strict=True)
    assert ckpt.parent == archive / "runs" / key
    selected_lock = read(Path(ready["selection_path"]))
    assert selected_lock["primary"] == key and selected_lock["best_epochs"][key] == epoch
    selected = next(row for row in selected_lock["models"] if row["key"] == key)
    assert selected["epoch"] == epoch and (archive / selected["checkpoint"]).resolve() == ckpt
    assert selected == ready["selected"] and selected["checkpoint_sha256"] == ready["checkpoint_sha256"]

    def relative(path):
        return Path(path).resolve(strict=True).relative_to(archive).as_posix()

    split_names = ("train", "dev", "test", "ood", "gen_diagnostic", "diagnostic")
    files = {name: relative(ready["data"][name]) for name in split_names}
    for split in ("dev", "test"):
        files[split + "_generation_only"] = relative(ready["drafts"][split]["generation_only"])
    files.update(
        checkpoint=relative(ckpt),
        selection=relative(ready["selection_path"]),
        manifest=relative(ready["data_manifest"]),
        dev_predictions=relative(ready["dev_predictions"]),
        test_predictions=relative(ready["test_predictions"]),
        metrics=relative(ready["metrics"]),
    )
    manifest = read(archive / files["manifest"])
    assert manifest["seed"] == SEED and manifest["protocol"] == TAG
    metrics = read(archive / files["metrics"])
    assert metrics["primary"] == key
    direct = metrics["models"][key]["test"]["generate"]
    assert ready["primary_regular"]["generate"] == direct

    hashes = {}
    source_files = (
        "grid.py",
        "model_run.py",
        "scoring.py",
        "data_build.py",
        "inventory.py",
        "raw/executor-point-sg.py",
        "fixed_protocol.json",
        "source_check.json",
    )
    for name in sorted(set(files.values()) | set(source_files)):
        hashes[name] = sha(archive / name)
    for split in split_names:
        assert hashes[files[split]] == manifest["sha256"][split] == ready["data_sha256"][split]
    assert hashes[files["checkpoint"]] == selected["checkpoint_sha256"]
    assert hashes[files["dev_predictions"]] == selected["dev_predictions_sha256"]
    for rel in set(files.values()) | (set(source_files) & ready["artifacts"].keys()):
        assert hashes[rel] == ready["artifacts"][rel]["sha256"], rel
    assert all(direct[m]["total"] == 40 for m in ("success", "feasible", "optimal"))
    ordinary = {s: bind_ordinary(archive, files, ready, hashes, s) for s in ("dev", "test")}
    excluded = bind_external(archive, files, hashes)
    protocol = read(archive / "fixed_protocol.json")
    result = dict(
        schema_version=2,
        run_tag=TAG,
        seed=SEED,
        archive=str(archive),
        selected=selected,
        files=files,
        hashes=hashes,
        direct=direct,
        regular_generation=ordinary,
        excluded_diagnostics=excluded,
        training_protocol=protocol,
        train_epochs=protocol["training_epochs"],
        model_dir=ready["model_dir"],
        tokenizer_dir=ready["tokenizer_dir"],
        p1_ready_sha256=hashlib.sha256(payload).hexdigest(),
        p1_snapshot="P1_INPUTS.json",
        p1_handoff_source=str(ready_path.resolve()),
    )
    dest.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    if (dest / "baseline.json").exists():
        previous = read(dest / "baseline.json")
        # A reproduction may read the same signed bytes at a different location.
        compare = dict(result, p1_handoff_source=previous["p1_handoff_source"])
        if compare != previous:
            raise RuntimeError("The directory is already bound to another P1 input version")
    else:
        save(dest / "P1_INPUTS.json", payload)
        save(dest / "baseline.json", encoded)
    assert sha(dest / "P1_INPUTS.json") == result["p1_ready_sha256"]
    return dest / "baseline.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=HERE)
    args = parser.parse_args()
    print(bind(args.handoff, args.dest))
