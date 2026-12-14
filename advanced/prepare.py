"""Bind advanced inputs to the two accepted handoffs and rebuild the matched wall probes."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

from contract import RUN, SEED, file_sha, write_atomic


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    items = [json.loads(line) for line in path.read_bytes().splitlines() if line]
    assert len({r["id"] for r in items}) == len(items), path
    return items


def lines(items):
    return b"".join(
        (json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for x in items
    )


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def declared(entry):
    return entry["sha256"] if isinstance(entry, dict) else entry


def output(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Different input version already present at {path}")
    else:
        write_atomic(path, data)


def map_probes(extra, drafts, excluded, execute, feedback, shortest, fixed, render):
    pairs = defaultdict(list)
    for row in extra:
        assert row["task"] == "generate" and row.get("generation_pair_id")
        pairs[row["generation_pair_id"]].append(row)
    inventory, accepted = [], []
    for pair_number, (pair_id, items) in enumerate(sorted(pairs.items()), 1):
        a, b = sorted(items, key=lambda r: r["id"])
        worlds = [{k: r[k] for k in ("start", "goal", "obstacles")} for r in (a, b)]
        assert a["start"] == b["start"] and a["goal"] == b["goal"] and a["layout_id"] != b["layout_id"]
        layouts = [a["layout_id"], b["layout_id"]]
        assert not set(layouts) & excluded
        assert all(shortest(w) for w in worlds)
        legal = [
            {action for action in ("up", "down", "left", "right") if execute(w, [action])["feasible"]}
            for w in worlds
        ]
        assert all(legal) and not legal[0].intersection(legal[1]), pair_id
        union = dict(worlds[0], obstacles=sorted(set(map(tuple, a["obstacles"] + b["obstacles"]))))
        common = shortest(union) is not None
        original = [drafts.get(r["id"]) for r in (a, b)]
        original_feedback = [
            feedback(execute(w, t.split())) if t is not None else None for w, t in zip(worlds, original)
        ]
        eligible_native = (
            original[0] is not None
            and original[0] == original[1]
            and original_feedback[0] == original_feedback[1] != "valid"
        )
        detail = dict(
            id=pair_id,
            source_ids=[a["id"], b["id"]],
            layouts=layouts,
            original_drafts=original,
            original_feedback=original_feedback,
            native_match=eligible_native,
            common_solution=common,
            probe_kind="generation",
            legal_first_actions=[sorted(v) for v in legal],
            accepted=not common,
            reason="shared_solution" if common else "eligible",
        )
        inventory.append(detail)
        if common:
            continue
        common_draft = next(
            (
                t
                for t in original
                if t is not None
                and feedback(execute(worlds[0], t.split()))
                == feedback(execute(worlds[1], t.split()))
                != "valid"
            ),
            None,
        )
        provenance = "existing"
        if common_draft is None:
            horizontal_first = pair_number % 2 == 1
            common_draft = " ".join(["wait", *fixed(worlds[0], horizontal_first)])
            provenance = "wait_then_endpoint_offsets"
        outcomes = [execute(w, common_draft.split()) for w in worlds]
        assert not outcomes[0]["success"] and feedback(outcomes[0]) == feedback(outcomes[1])
        prompts = [
            render(dict(w, task="repair", candidate=common_draft.split(), execution=ex))
            for w, ex in zip(worlds, outcomes)
        ]
        assert prompts[0].partition(" Candidate:")[2] == prompts[1].partition(" Candidate:")[2]
        accepted.append(
            dict(
                **detail,
                worlds=worlds,
                prompts=prompts,
                draft=common_draft,
                feedback=feedback(outcomes[0]),
                provenance=provenance,
                difficulties=[a["difficulty"], b["difficulty"]],
                source_rows=[[r.get("source"), r.get("source_index")] for r in (a, b)],
            )
        )
    return inventory, accepted


def diagnostic_inputs(stage, archive, p1, regular, excluded, hashes, model):
    """Resolve the accepted additional splits. Regular tasks never supply probe pairs."""
    from data_build import identity
    from grid import execute
    from scoring import parse_diagnosis

    prefix = "data/" if stage == "test" else "data_preview/"
    signed = p1["artifacts"]

    def checked(rel, parent_digest=None):
        digest = file_sha(archive / rel)
        if rel in signed:
            assert declared(signed[rel]) == digest, rel
        else:
            assert parent_digest, rel
        if parent_digest:
            assert parent_digest == digest, rel
        hashes[rel] = digest
        return archive / rel

    dmanifest = read(checked(prefix + "manifest.json"))
    assert dmanifest["protocol"] == RUN and dmanifest["sha256"]["dev"] == p1["data_sha256"]["dev"]
    sets = ("gen_diagnostic", "diagnostic")
    generation, verification, preds = [], [], {}
    scores = read(checked("results/final_summary.json"))["input_hashes"] if stage == "test" else {}
    for key in sets:
        rel = prefix + key + ".jsonl"
        branch = p1["diagnostics"]["generation" if key == "gen_diagnostic" else "verification"]

        def artifact_key(field):
            return (
                PurePosixPath(branch[stage + "_" + field])
                .relative_to(PurePosixPath(p1["run_dir"]))
                .as_posix()
            )

        assert artifact_key("data") == rel
        data = rows(checked(rel, dmanifest["sha256"][key]))
        assert all(r["task"] == ("generate" if key == "gen_diagnostic" else "verify") for r in data), rel
        generation.extend(r for r in data if r["task"] == "generate")
        verification.extend(r for r in data if r["task"] == "verify")
        if stage + "_predictions" in branch:
            pr = artifact_key("predictions")
            if stage == "test":
                prediction_proof = scores[model["key"] + "/" + key]
                assert prediction_proof["data"] == hashes[rel]
                expected = prediction_proof["predictions"]
            else:
                proof = read(checked(str(PurePosixPath(pr).with_suffix("")) + "_provenance.json"))
                assert (
                    proof["checkpoint_sha256"] == model["checkpoint_sha256"]
                    and proof["data_sha256"] == hashes[rel]
                )
                expected = proof["predictions_sha256"]
            predictions = rows(checked(pr, expected))
            assert {r["id"] for r in predictions} == {r["id"] for r in data}
            preds.update({r["id"]: r["prediction"] for r in predictions})
    extra = generation + verification
    assert len({r["id"] for r in extra}) == len(extra)
    exclusions = {identity(r) for r in regular}
    assert all(identity(r) not in exclusions and r["layout_id"] not in excluded for r in extra)
    assert {identity(r) for r in generation}.isdisjoint(identity(r) for r in verification)
    gen_counts = Counter(r["generation_pair_id"] for r in generation)
    ver_counts = Counter(r["pair_id"] for r in verification)
    assert set(gen_counts).isdisjoint(ver_counts)
    assert all(n == 2 for n in [*gen_counts.values(), *ver_counts.values()])
    if stage == "test":
        assert len(gen_counts) == len(ver_counts) == 8 and len(regular) == 168

    def anchor(row):
        serial = json.dumps([6, 6, sorted(row["obstacles"])], separators=(",", ":")).encode()
        layout_digest = digest(serial)
        assert row["layout_id"] == layout_digest[:20]
        result = {k: row[k] for k in ("id", "task", "layout_id", "start", "goal")}
        result["layout_sha256"] = layout_digest
        if row.get("generation_pair_id") or row.get("pair_id"):
            result["pair_id"] = row.get("generation_pair_id") or row["pair_id"]
        return result

    ver_rows = []
    for r in verification:
        if r["id"] not in preds:
            continue
        world = {k: r[k] for k in ("start", "goal", "obstacles")}
        raw = preds[r["id"]]
        truth = execute(world, r["candidate"])
        assert truth == r["execution"]
        ver_rows.append(
            dict(
                id=r["id"],
                pair_id=r["pair_id"],
                world=world,
                candidate=" ".join(r["candidate"]),
                prediction=raw,
                label=parse_diagnosis(raw)[0],
                gold="valid" if truth["success"] else "invalid",
            )
        )
    profile = dict(
        source="p1_additional_diagnostic" if stage == "test" else "p1_development_diagnostic",
        generation_pair_ids=sorted(gen_counts),
        verification_pair_ids=sorted(ver_counts),
        generation_prediction_source="p1_diagnostic_predictions"
        if all(r["id"] in preds for r in generation)
        else "endpoint_rule_dev",
        verification_rows=ver_rows,
        regular_map_anchors=[anchor(r) for r in regular],
        generation_map_anchors=[anchor(r) for r in generation],
        verification_map_anchors=[anchor(r) for r in verification],
    )
    return generation, preds, profile


def prepare(args):
    p1, p2 = read(args.p1), read(args.p2)
    assert p1["run_tag"] == p2["run_tag"] == RUN and p1["inference_ready"]
    assert p2["stage"] == "part2_items_1_2" and p2["ready"] and p2["status"] == "complete"
    assert p1["seed"] == p2["seed"] == SEED
    archive = (args.archive or Path(p1["checkpoint"]).parents[2]).resolve()
    # Both absolute server paths can be relocated when the archives are copied.
    p2root = args.part2_run
    if p2root is None:
        entry = p2["artifacts"]["results/dev.jsonl"]
        origin = next(entry[k] for k in ("server_path", "server", "path") if entry.get(k))
        p2root = Path(origin).parents[1]
    p2root = p2root.resolve()
    base = read(p2root / "baseline.json")
    assert base["run_tag"] == RUN and base["seed"] == SEED
    assert file_sha(p2root / "baseline.json") == declared(p2["artifacts"]["baseline.json"])
    snapshot_path = p2root / base["p1_snapshot"]
    assert file_sha(snapshot_path) == base["p1_ready_sha256"]
    snapshot = read(snapshot_path)
    model = base["selected"]
    assert (
        model == p2["selected"] == p1["selected"]
        and base["p1_ready_sha256"] == p2["upstream"]["p1_ready_sha256"]
    )
    assert snapshot["primary"] == p1["primary"] == model["key"]
    assert int(snapshot["best_epoch"]) == int(p1["best_epoch"]) == model["epoch"]
    assert read(archive / "selection.json")["primary"] == model["key"]
    assert read(archive / "data/manifest.json")["protocol"] == RUN
    files = base["files"]
    stage = args.stage
    groups = ["dev"] if stage == "dev" else ["single", "double", "generated"]
    split = "dev" if stage == "dev" else "test"
    pred_key = "dev_predictions" if stage == "dev" else "test_predictions"
    names = {files[k] for k in ("train", split, "manifest", "checkpoint", "selection", pred_key)}
    if stage == "test":
        names.update(files[k] for k in ("dev", "ood"))
    names.update(
        (
            "grid.py",
            "data_build.py",
            "inventory.py",
            "scoring.py",
            "model_run.py",
            "source_check.json",
            "fixed_protocol.json",
            "raw/executor-point-sg.py",
        )
    )
    hashes = {}
    for rel in sorted(names):
        actual = file_sha(archive / rel)
        assert base["hashes"][rel] == actual, rel
        if rel in snapshot["artifacts"]:
            assert declared(snapshot["artifacts"][rel]) == declared(p1["artifacts"][rel]) == actual, rel
        hashes[rel] = actual
    assert hashes[model["checkpoint"]] == model["checkpoint_sha256"]
    sys.path.insert(0, str(archive))
    from grid import execute, fixed, shortest
    from data_build import feedback, render

    split_rows = rows(archive / files[split])
    gen = [r for r in split_rows if r["task"] == "generate"]
    assert Counter(r["difficulty"] for r in gen) == {"A": 16, "B": 12, "C": 12}
    assert all(not r.get("generation_pair_id") for r in gen)
    predictions = rows(archive / files[pred_key])
    assert [r["id"] for r in split_rows] == [r["id"] for r in predictions]
    drafts = {r["id"]: r["prediction"] for r in predictions}
    out_rows, group_hashes, single = [], {}, {}
    for group in groups:
        path = "results/" + group + ".jsonl"
        group_hashes[group] = file_sha(p2root / path)
        assert group_hashes[group] == declared(p2["artifacts"][path]), path
        records = rows(p2root / path)
        generated = group in ("generated", "dev")
        src = (
            rows(archive / files["ood"])
            if group == "double"
            else [s for s in split_rows if (s["task"] == "generate") == generated]
        )
        for r, s in zip(records, src, strict=True):
            w = {k: s[k] for k in ("start", "goal", "obstacles")}
            draft = drafts[s["id"]] if generated else " ".join(s["candidate"])
            assert (r["id"], r["world"], r["draft"], r["layout_id"], r["difficulty"], r["distance"]) == (
                s["id"],
                w,
                draft,
                s["layout_id"],
                s["difficulty"],
                s["distance"],
            )
            ex = execute(w, draft.split())
            branch = r["symbolic"]
            assert ex == r["direct"]["execution"] and feedback(ex) == branch["feedback"]
            prompt = (
                None
                if ex["success"]
                else render(dict(w, task="repair", candidate=draft.split(), execution=ex))
            )
            if prompt is None:
                assert branch["repair"] is None and branch["final"] == draft
            else:
                assert (branch["repair"]["input"], branch["repair"]["output"]) == (prompt, branch["final"])
            assert execute(w, branch["final"].split()) == branch["score"]["execution"]
            assert r["paired_id"] == s.get("paired_id")
            item = dict(
                id=r["id"],
                group=group,
                world=w,
                draft=draft,
                feedback=branch["feedback"],
                prompt=prompt,
                difficulty=s["difficulty"],
                layout_id=s["layout_id"],
                distance=s["distance"],
                source_task=s["task"],
                paired_id=r["paired_id"],
                reused_from=r["reused_from"],
                greedy=branch["final"],
                self_final=r["self"]["final"],
            )
            if group == "single":
                single[r["id"]] = item
            if group == "double":
                parent = single[item["paired_id"]]
                assert (parent["world"], parent["difficulty"]) == (w, s["difficulty"])
                if ex["success"]:
                    assert parent["draft"] == draft and item["reused_from"] == parent["id"]
                else:
                    assert item["reused_from"] is None and len(s["edits"]) == 2 and parent["prompt"]
            out_rows.append(item)
    assert len({r["id"] for r in out_rows}) == len(out_rows)
    excluded = {r["layout_id"] for r in rows(archive / files["train"])}
    if stage == "test":
        excluded |= {r["layout_id"] for r in rows(archive / files["dev"])}
    extra, diagnostic_drafts, profile = diagnostic_inputs(
        stage, archive, p1, split_rows, excluded, hashes, model
    )
    inventory, maps = map_probes(
        extra, diagnostic_drafts, excluded, execute, feedback, shortest, fixed, render
    )
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    layers = {"inputs": lines(out_rows), "probes": lines(maps), "inventory": lines(inventory)}
    for role, blob in layers.items():
        suffix = ".jsonl" if role == "inputs" else "." + role + ".jsonl"
        output(out / (stage + suffix), blob)
    manifest = dict(
        schema_version=2,
        run_id=RUN,
        stage=stage,
        seed=SEED,
        archive=str(archive),
        model=model,
        diagnostic_profile=profile,
        datasets={stage: {k + "_sha256": digest(v) for k, v in layers.items()}},
        hashes=hashes,
        p2=dict(run_id=RUN, source_run=str(p2root), groups=group_hashes),
        lineage=dict(
            p1_snapshot_sha256=base["p1_ready_sha256"],
            p1_ready_sha256=file_sha(args.p1),
            p2_ready_sha256=file_sha(args.p2),
            p2_baseline_sha256=file_sha(p2root / "baseline.json"),
        ),
        counts=dict(rows=len(out_rows), pairs=len(maps), inspected_pairs=len(inventory)),
    )
    output(
        out / (stage + ".manifest.json"),
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(),
    )
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["dev", "test"])
    p.add_argument("--p1", type=Path, required=True)
    p.add_argument("--p2", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--part2-run", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "inputs")
    result = prepare(p.parse_args())
    print(result["stage"], result["counts"], result["model"]["repo"], result["model"]["epoch"])
