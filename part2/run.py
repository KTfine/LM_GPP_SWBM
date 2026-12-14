"""One-round paired P2 inference. Run on Linux via the project scripts/run-gpu."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE = Path(__file__).resolve().parent
TAG = "abc-cross-v1-diag8"
START = time.monotonic()
STARTED = datetime.now(timezone.utc).isoformat()
sys.dont_write_bytecode = True
RULES = [
    "Compare only the frozen 40 ordinary generation drafts. Exclude both external paired diagnostics from all P2 denominators.",
    "Keep valid or unparseable; a full-match invalid diagnosis triggers exactly one repair.",
    "Preserve the predicted positive step even when it exceeds the action count.",
    "Submit the first repair, without rescoring to choose a fallback or a second round.",
    "Self branch commits its final text before the executor sees this candidate.",
    "Both branches use the selected P1 model, its training renderer, singleton greedy decode and 64-token cap.",
    "Reuse each identical valid control from the single group exactly once in the double group.",
    "Assess complete strings with P1 scoring.judge. First failures use one-based action indices.",
    "Choose the smallest lexical ID within each displayed behavior when that behavior occurs.",
]


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, data, lines=False):
    if lines:
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data)
    else:
        payload = json.dumps(data, indent=2) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(payload.encode("utf-8"))
    temp.replace(path)


def bind_inputs(base, ready, dev):
    archive = Path(base["archive"])
    files = base["files"]
    selected = base["selected"]
    assert base["run_tag"] == TAG and base["seed"] == 405106
    assert sha(ready) == base["p1_ready_sha256"], ready
    assert files["checkpoint"] == selected["checkpoint"]
    assert base["hashes"][files["checkpoint"]] == selected["checkpoint_sha256"]
    required = (
        ("dev", "dev_predictions", "dev_generation_only", "checkpoint", "selection", "manifest")
        if dev
        else tuple(files)
    )
    for role in required:
        assert files[role] in base["hashes"], role
    heldout = {
        files[k]
        for k in (
            "test",
            "ood",
            "gen_diagnostic",
            "diagnostic",
            "test_predictions",
            "test_generation_only",
            "metrics",
        )
    }
    for rel, expected in base["hashes"].items():
        if not (dev and rel in heldout):
            assert sha(archive / rel) == expected, rel
    return archive


class API:
    """Verified, archive-local P1 prompt, scorer and detector implementations."""

    def __init__(self, archive):
        sys.path.insert(0, str(archive))
        import data_build
        import grid
        import scoring
        import model_run

        for module in (data_build, grid, scoring, model_run):
            assert Path(module.__file__).resolve().parent == archive.resolve()
        assert model_run.DECODE == 64
        self.render = data_build.render
        self.feedback = data_build.feedback
        self.execute = grid.execute
        self.judge = scoring.judge
        self.parse = scoring.parse_diagnosis
        self.model_class = model_run.Experiment


def configure_model(api, base, archive):
    import torch

    torch.manual_seed(base["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    selected = base["selected"]
    model = api.model_class(selected["key"])
    assert (
        model.weight_dir.resolve()
        == Path(base["model_dir"]).resolve()
        == Path(base["tokenizer_dir"]).resolve()
    )
    assert model.source["revision"] == selected["revision"] and model.source["repo"] == selected["repo"]
    for name, info in model.source["files"].items():
        assert sha(model.weight_dir / name) == info["sha256"]
    state = torch.load(archive / base["files"]["checkpoint"], map_location="cpu", weights_only=True)
    model.model.load_state_dict(state, strict=True)
    model.model.eval()
    return model


def repair(api, call, world, draft, diagnosis, role):
    """Only a complete invalid diagnosis triggers a single rewrite."""
    label, step, reason = api.parse(diagnosis)
    event = dict(
        feedback=diagnosis,
        label=label,
        step=step,
        reason=reason,
        decision="keep_" + label,
        repair=None,
        final=draft,
    )
    if label == "invalid":
        prompt = api.render(
            dict(
                world,
                task="repair",
                candidate=draft.split(),
                execution=dict(success=False, step=step, reason=reason),
            )
        )
        output = call(role, prompt)
        event.update(decision="repair", repair=output, final=output["output"])
    return event


def infer_row(api, call, row, draft, prior=None):
    """Score the original draft and two independent attempts at fixing that draft."""
    world = {k: row[k] for k in ("start", "goal", "obstacles")}
    reuse = None
    if prior is not None:
        assert world == prior["world"]
        if prior["draft"] == draft:
            assert not row["edits"] and prior["direct"]["success"]
            reuse = prior["id"]
    if reuse:
        verifier, own, oracle = [dict(prior[k]) for k in ("verifier", "self", "symbolic")]
    else:
        # The self checker and its repairer receive only the map, the draft and their own text.
        prompt = api.render(dict(world, task="verify", candidate=draft.split()))
        verifier = call("verify", prompt)
        own = repair(api, call, world, draft, verifier["output"], "self")
        diagnostic = api.feedback(api.execute(world, draft.split()))
        oracle = repair(api, call, world, draft, diagnostic, "symbolic")
    score_input = dict(world, task="generate", distance=row["distance"])
    direct = api.judge(score_input, draft)
    for b in (own, oracle):
        b["score"] = api.judge(score_input, b["final"])
    result = dict(
        run_tag=TAG,
        id=row["id"],
        paired_id=row.get("paired_id"),
        reused_from=reuse,
        input=row["input"],
        source_task=row["task"],
        distance=row["distance"],
        layout_id=row["layout_id"],
        difficulty=row["difficulty"],
        world=world,
        draft=draft,
        edits=row.get("edits"),
        direct=direct,
        verifier=verifier,
        self=own,
        symbolic=oracle,
        new_model_calls=0
        if reuse
        else 1 + int(own["repair"] is not None) + int(oracle["repair"] is not None),
    )
    if "single_checks" in row:
        result["single_checks"] = row["single_checks"]
    return result


def align(source, predictions):
    ids = [r["id"] for r in source]
    by_id = {p["id"]: p["prediction"] for p in predictions}
    assert len(set(ids)) == len(ids) == len(predictions) == len(by_id) and by_id.keys() == set(ids)
    return by_id


def group_counts(records):
    fresh = [r for r in records if r["reused_from"] is None]
    return dict(
        rows=len(records),
        reused=len(records) - len(fresh),
        verify=len(fresh),
        self_repair=sum(r["self"]["decision"] == "repair" for r in fresh),
        symbolic_repair=sum(r["symbolic"]["decision"] == "repair" for r in fresh),
        synchronized_decode_seconds=sum(
            r["verifier"]["seconds"]
            + sum(r[b]["repair"]["seconds"] for b in ("self", "symbolic") if r[b]["repair"])
            for r in fresh
        ),
    )


class Session:
    """Track only occupied process time, not the delay between retries."""

    def __init__(self, folder):
        self.progress = folder
        self.path = folder / "sessions.json"
        self.sessions = read(self.path) if self.path.is_file() else []
        if self.sessions and self.sessions[-1]["status"] == "running":
            self.sessions[-1]["status"] = "interrupted_after_last_checkpoint"
        self.current = dict(
            started_utc=STARTED,
            seconds=0.0,
            gpu_uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            status="running",
            pending_call=None,
            calls_started=0,
            calls_completed=0,
            peak_allocated_MiB=0.0,
            peak_reserved_MiB=0.0,
        )
        self.sessions.append(self.current)
        self.tick()

    def tick(self, **updates):
        self.current.update(updates, seconds=time.monotonic() - START, last_checkpoint_utc=utc())
        write(self.path, self.sessions)

    def memory(self, torch):
        self.current.update(
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        )

    def complete(self, folder, role, prompt, model):
        cache = folder / (role + ".json")
        if cache.is_file():
            saved = read(cache)
            assert saved["input"] == prompt
            return saved
        self.tick(
            pending_call=dict(item=folder.name, group=folder.parent.name, role=role),
            calls_started=self.current["calls_started"] + 1,
        )
        started = time.monotonic()
        tokens, lengths = model.encode([{"input": prompt}])
        (output,) = model.decode(tokens)
        event = dict(
            input=prompt, output=output, seconds=time.monotonic() - started, input_tokens=lengths["max"]
        )
        write(cache, event)
        self.tick(pending_call=None, calls_completed=self.current["calls_completed"] + 1)
        return event


def run_group(api, model, records, name, predictions, paired, progress, session):
    finished = []
    for index, row in enumerate(records):
        # Numeric folders avoid interpreting data IDs as filesystem paths.
        folder = progress / name / f"{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder / "record.json"
        draft = predictions[row["id"]] if row["task"] == "generate" else " ".join(row["candidate"])
        if record_path.is_file():
            record = read(record_path)
            assert record["id"] == row["id"] and record["draft"] == draft and record["run_tag"] == TAG
        else:

            def call(role, prompt):
                return session.complete(folder, role, prompt, model)

            prior = paired[row["paired_id"]] if paired is not None else None
            record = infer_row(api, call, row, draft, prior)
            write(record_path, record)
            session.tick()
        finished.append(record)
    return finished


def seal_dev(out, runtime, base):
    decisions = Counter(r["self"]["decision"] for r in rows(out / "dev.jsonl"))
    assert sum(decisions.values()) == 40
    write(
        out / "protocol_lock.json",
        dict(
            **runtime["hashes"],
            run_tag=TAG,
            seed=base["seed"],
            selected=base["selected"],
            started_utc=runtime["started_utc"],
            locked_utc=utc(),
            dev_result_sha256=sha(out / "dev.jsonl"),
            dev_runtime_sha256=sha(out / "dev_runtime.json"),
            dev_self_decisions=dict(decisions),
            rules=RULES,
        ),
    )


def stage_inputs(args):
    """Require the same data, model and code as the completed development run."""
    base = read(args.baseline)
    dev = args.stage == "dev"
    ready = args.p1_ready or args.baseline.parent / base["p1_snapshot"]
    assert base["run_tag"] == TAG and sha(ready) == base["p1_ready_sha256"]
    hashes = dict(
        run_sha256=sha(Path(__file__)),
        baseline_sha256=sha(args.baseline),
        p1_ready_sha256=base["p1_ready_sha256"],
    )
    out = args.out
    lock_path = out / "protocol_lock.json"
    signature = dict(stage=args.stage, run_tag=TAG, **hashes)
    if not dev:
        lock = read(lock_path)
        assert all(lock[k] == v for k, v in hashes.items()) and lock["rules"] == RULES
        assert lock["run_tag"] == TAG and lock["dev_result_sha256"] == sha(out / "dev.jsonl")
        assert lock["dev_runtime_sha256"] == sha(out / "dev_runtime.json") and lock["locked_utc"] <= STARTED
        signature["protocol_lock_sha256"] = sha(lock_path)
    return base, ready, hashes, signature


def already_finished(stage, out, base, hashes, signature):
    dev = stage == "dev"
    lock_path = out / "protocol_lock.json"
    done = out / (stage + "_runtime.json")
    if done.exists():
        runtime = read(done)
        assert runtime["hashes"] == hashes and runtime["signature"] == signature
        for name, expected in runtime["artifact_sha256"].items():
            assert sha(out / name) == expected
        if dev and not lock_path.is_file():
            seal_dev(out, runtime, base)
        print(stage, "already complete", flush=True)
        return True
    return False


def start_session(stage, out, signature):
    progress = out / ".progress" / stage
    progress.mkdir(parents=True, exist_ok=True)
    binding = progress / "binding.json"
    if binding.exists():
        assert read(binding) == signature, "Progress belongs to different inputs, code, or dev lock"
    else:
        assert not any(progress.iterdir()), "Unbound progress"
        write(binding, signature)
    return Session(progress)


def generation_inputs(archive, base, stage):
    """Match the 40 original drafts by question ID and exclude diagnostic pairs."""
    dev = stage == "dev"
    entries = base["files"]
    dataset = rows(archive / entries[stage])
    all_preds = align(dataset, rows(archive / entries[stage + "_predictions"]))
    gen = [r for r in dataset if r["task"] == "generate"]
    subset_path = archive / entries[stage + "_generation_only"]
    preds = align(gen, rows(subset_path))
    proof = base["regular_generation"][stage]
    assert len(gen) == proof["count"] == 40
    assert [r["id"] for r in gen] == proof["ids"] and sha(subset_path) == proof["sha256"]
    assert preds == {k: all_preds[k] for k in proof["ids"]}
    assert Counter(r["difficulty"] for r in gen) == proof["by_difficulty"] == {"A": 16, "B": 12, "C": 12}
    if not dev:
        for d in base["excluded_diagnostics"].values():
            assert set(d["ids"]).isdisjoint(r["id"] for r in dataset)
    return dataset, gen, preds, proof


def evaluate_groups(api, model, base, archive, stage, session):
    """The test stage also pairs single and double errors on the same maps."""
    dataset, gen, preds, proof = generation_inputs(archive, base, stage)
    dev = stage == "dev"
    progress = session.progress
    groups = {}
    name = "dev" if dev else "generated"
    groups[name] = run_group(api, model, gen, name, preds, None, progress, session)
    if not dev:
        for metric, expected in base["direct"].items():
            assert (sum(r["direct"][metric] for r in groups[name]), len(gen)) == (
                expected["n"],
                expected["total"],
            )
        singles = [r for r in dataset if r["task"] != "generate"]
        doubles = rows(archive / base["files"]["ood"])
        assert len(singles) == len(doubles) == 128
        assert {r["id"] for r in singles} == {r["paired_id"] for r in doubles}
        groups["single"] = run_group(api, model, singles, "single", {}, None, progress, session)
        paired = {r["id"]: r for r in groups["single"]}
        groups["double"] = run_group(api, model, doubles, "double", {}, paired, progress, session)
        assert sum(r["reused_from"] is not None for r in groups["double"]) == 32
    else:
        assert api.parse("invalid | step=0 | reason=obstacle")[0] == "unparseable"
        assert api.parse("valid")[0] == "valid"
        assert api.parse("invalid | step=2 | reason=boundary") == ("invalid", 2, "boundary")
    return groups, proof


def save_runtime(args, base, hashes, signature, session, groups, proof):
    dev = args.stage == "dev"
    done = args.out / (args.stage + "_runtime.json")
    import torch
    import transformers

    out = args.out
    history = session.sessions
    counts = {name: group_counts(records) for name, records in groups.items()}
    runtime = dict(
        run_tag=TAG,
        p1_ready_sha256=base["p1_ready_sha256"],
        hashes=hashes,
        signature=signature,
        generation_only_sha256=proof["sha256"],
        regular_generation_ids=proof["ids"],
        started_utc=history[0]["started_utc"],
        finished_utc=utc(),
        counts=counts,
        selected=base["selected"],
        seconds=sum(s["seconds"] for s in history),
        partial_session_time_lower_bound=any(
            s["status"] == "interrupted_after_last_checkpoint" for s in history
        ),
        sessions=history,
        gpu=torch.cuda.get_device_name(0),
        gpu_uuid=session.current["gpu_uuid"],
        peak_allocated_MiB=max(s["peak_allocated_MiB"] for s in history),
        peak_reserved_MiB=max(s["peak_reserved_MiB"] for s in history),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        artifact_sha256={k + ".jsonl": sha(out / (k + ".jsonl")) for k in groups},
    )
    write(done, runtime)
    if dev:
        seal_dev(out, runtime, base)
    print(json.dumps(counts), flush=True)


def run_stage(args):
    """Run each feedback branch once and retain finished questions for retries."""
    base, ready, hashes, signature = stage_inputs(args)
    if already_finished(args.stage, args.out, base, hashes, signature):
        return

    import torch

    session = start_session(args.stage, args.out, signature)
    try:
        archive = bind_inputs(base, ready, args.stage == "dev")
        api = API(archive)
        model = configure_model(api, base, archive)
        session.memory(torch)
        session.tick()
        groups, proof = evaluate_groups(api, model, base, archive, args.stage, session)
        for name, records in groups.items():
            write(args.out / (name + ".jsonl"), records, lines=True)
        session.memory(torch)
        session.tick(status="complete")
    except BaseException as exc:
        if torch.cuda.is_initialized():
            session.memory(torch)
        session.tick(status="failed", error=type(exc).__name__)
        raise
    save_runtime(args, base, hashes, signature, session, groups, proof)


if __name__ == "__main__":
    import fcntl

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "test"])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    parser.add_argument("--p1-ready", type=Path, help="Exact P1_READY.json used to prepare baseline.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_stage(args)
