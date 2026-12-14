"""Run seven paired decoding conditions and the manifest-bound diag8 generation probes."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

START = time.perf_counter()
HERE = Path(__file__).resolve().parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_bytes())


def parse_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode())
    tmp.replace(path)


def verify_inputs(stage, manifest, inputs, probes):
    from contract import RUN, SEED

    assert manifest["run_id"] == RUN and manifest["stage"] == stage and manifest["seed"] == SEED
    expected = manifest["datasets"][stage]
    assert sha(inputs) == expected["inputs_sha256"] and sha(probes) == expected["probes_sha256"]
    archive = Path(manifest["archive"]).resolve()
    selected = manifest["model"]
    assert sha(archive / selected["checkpoint"]) == selected["checkpoint_sha256"]
    for name, digest in manifest["hashes"].items():
        assert sha(archive / name) == digest, name
    return archive, selected


def verify_diagnostic_profile(stage, manifest, paired):
    profile = manifest["diagnostic_profile"]
    expected_source = "p1_additional_diagnostic" if stage == "test" else "p1_development_diagnostic"
    assert profile["source"] == expected_source, "Wrong diagnostic source"

    def declared(key):
        labels = profile[key]
        assert isinstance(labels, list) and all(isinstance(s, str) and s for s in labels)
        assert len(labels) == len(set(labels)), key
        return set(labels)

    generation = declared("generation_pair_ids")
    verification = declared("verification_pair_ids")
    assert generation.isdisjoint(verification), "Generation and verification IDs overlap"
    ids = {r["id"] for r in paired}
    assert len(paired) == len(ids) and ids <= generation
    for r in paired:
        assert r["probe_kind"] == "generation" and len(set(r["source_ids"])) == len(r["source_ids"]) == 2, (
            r["id"]
        )
    if stage == "test":
        assert len(generation) == len(verification) == 8, "Incomplete registered formal diag8 inventory"
    return profile


def bind_model(archive, selected):
    sys.path.insert(0, str(archive))
    import model_run
    from grid import execute
    from data_build import feedback, render
    import torch

    assert Path(model_run.__file__).resolve().parent == archive
    exp = model_run.Experiment(selected["key"])
    assert exp.source["revision"] == selected["revision"] and exp.source["repo"] == selected["repo"]
    for name, info in exp.source["files"].items():
        assert sha(exp.weight_dir / name) == info["sha256"], name
    state = torch.load(archive / selected["checkpoint"], map_location="cpu", weights_only=True)
    exp.model.load_state_dict(state, strict=True)
    del state
    exp.model.eval()
    return exp, model_run, execute, feedback, render


def validate_request(world, draft, prompt, feedback_text, execute, feedback, render):
    ex = execute(world, draft.split())
    assert feedback_text == feedback(ex)
    expected = (
        None if ex["success"] else render(dict(world, task="repair", candidate=draft.split(), execution=ex))
    )
    assert prompt == expected, "Repair template mismatches the frozen Part 1 renderer"


def configure_device(seed):
    """Use the GPU assigned by the course launcher, with deterministic inference."""
    import torch

    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")


def verify_stage(stage, out, model):
    if stage == "test":
        from contract import check_lock

        lock = check_lock(out)
        assert lock["model"] == model and lock["utc"] <= utc()
        assert read(out / "dev.runtime.json")["model"] == model, "Selection differs from locked dev"
    elif (out / "lock.json").exists() and not (out / "dev.runtime.json").exists():
        raise ValueError("An existing development lock has no completed development run")


def resume_stage(part, out, stage, identity):
    """A partial run can only resume with exactly the same inputs and code."""
    stamp = part / "binding.json"
    if stamp.exists():
        assert read(stamp) == identity, "Refusing to mix different protocols, inputs, software or GPUs"
    else:
        assert not any(part.iterdir()), "Unbound partial directory"
        write(stamp, identity)
    runtime = out / (stage + ".runtime.json")
    if runtime.exists():
        finished = read(runtime)
        assert finished["binding"] == identity
        for name, value in finished["output_hashes"].items():
            assert sha(out / name) == value
        print(stage, "already complete", flush=True)
        return None
    return runtime


class Decoder:
    """One frozen model and one set of token rules shared across questions."""

    def __init__(self, archive, model):
        from decode import action_encodings, physical_pieces, check_rules

        self.exp, model_run, self.execute, self.feedback, self.render = bind_model(archive, model)
        self.options = dict(
            max_new_tokens=model_run.DECODE,
            min_length=0,
            do_sample=False,
            early_stopping=False,
            no_repeat_ngram_size=0,
            repetition_penalty=1.0,
            length_penalty=1.0,
            forced_bos_token_id=None,
            forced_eos_token_id=None,
        )
        assert self.options["max_new_tokens"] == 64
        tok = self.exp.tokenizer
        self.enc = action_encodings(tok)
        self.pieces = physical_pieces(tok)
        self.checks = check_rules(tok, self.enc, self.pieces, self.execute)

    def infer(self, world, prompt, arm):
        from decode import decode

        return decode(self.exp, prompt, world, arm, self.enc, self.pieces, self.options, self.execute)

    def main_record(self, row, index):
        """Keep valid drafts. Rotate the order of the seven conditions for failed drafts."""
        from decode import ARMS

        world, prompt = row["world"], row["prompt"]
        validate_request(
            world, row["draft"], prompt, row["feedback"], self.execute, self.feedback, self.render
        )
        arms = {}
        if prompt is not None:
            offset = index % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                arms[arm] = self.infer(world, prompt, arm)
        return dict(row, arms=arms)

    def probe_record(self, row, index):
        """Run the same draft on both maps and cross-check each route on both."""
        worlds, prompts = row["worlds"], row["prompts"]
        assert len(worlds) == len(prompts) == 2
        assert worlds[0]["start"] == worlds[1]["start"] and worlds[0]["goal"] == worlds[1]["goal"]
        outputs = []
        for world, prompt in zip(worlds, prompts, strict=True):
            validate_request(
                world, row["draft"], prompt, row["feedback"], self.execute, self.feedback, self.render
            )
            assert prompt is not None
            result = self.infer(world, prompt, "plain4")
            for candidate in result["pool"]:
                candidate["on_maps"] = [self.execute(w, candidate["text"].split()) for w in worlds]
            outputs.append(result)
        return dict(row, outputs=outputs)


def write_records(stage, out, part, decoder, paired, main_rows, usage):
    """Keep one atomic file per item so a retry only recomputes unfinished items."""
    output_hashes = {}
    for name, records, build in (
        ("probes", paired, decoder.probe_record),
        ("pools", main_rows, decoder.main_record),
    ):
        target = out / (stage + "." + name + ".jsonl")
        temp = target.with_suffix(".tmp")
        with temp.open("wb") as stream:
            for i, r in enumerate(records):
                path = part / f"{name}-{i:06d}.json"
                if path.exists():
                    # The complete input stream SHA and source hashes are in binding.json.
                    item = read(path)
                    assert all(item.get(k) == v for k, v in r.items()), path
                else:
                    write(path, build(r, i))
                    usage(False)
                stream.write(path.read_bytes())
                if (i + 1) % 25 == 0 or i + 1 == len(records):
                    print(stage, name, i + 1, "/", len(records), flush=True)
        temp.replace(target)
        output_hashes[target.name] = sha(target)
    return output_hashes


def save_runtime(runtime, decoder, identity, paired, logs, output_hashes):
    import torch
    import transformers
    from decode import ARMS

    diagnostic_profile = identity["diagnostic_profile"]
    model, seed = identity["model"], identity["seed"]
    exp, enc = decoder.exp, decoder.enc
    tok, checks, options = exp.tokenizer, decoder.checks, decoder.options

    def single_tokens(phase):
        return (
            {word: ids[0] for word, ids in enc[phase].items()}
            if all(len(ids) == 1 for ids in enc[phase].values())
            else {}
        )

    write(
        runtime,
        dict(
            start=logs[0]["start"],
            finish=utc(),
            binding=identity,
            model=model,
            checkpoint=model,
            diagnostic_profile=diagnostic_profile,
            registered_generation_pair_count=len(diagnostic_profile["generation_pair_ids"]),
            registered_verification_pair_count=len(diagnostic_profile["verification_pair_ids"]),
            accepted_generation_pair_count=len(paired),
            accepted_generation_pair_ids=[r["id"] for r in paired],
            probe_pair_count=len(paired),
            probe_model_calls=2 * len(paired),
            decode=options,
            renormalize_logits=False,
            seed=seed,
            arms=ARMS,
            rule_checks=checks,
            canonical_initial_ids=single_tokens("initial"),
            canonical_ids=single_tokens("continuation"),
            action_encodings=enc,
            pad_id=tok.pad_token_id,
            eos_id=tok.eos_token_id,
            decoder_start_id=exp.model.config.decoder_start_token_id,
            tokenizer=type(tok).__name__,
            source_info=exp.source,
            weight_dir=str(exp.weight_dir),
            model_class=type(exp.model).__name__,
            parameters=sum(p.numel() for p in exp.model.parameters()),
            python=platform.python_version(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0),
            uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            attempts=logs,
            wall_seconds=sum(v["seconds"] for v in logs),
            cpu_seconds=sum(v["cpu_seconds"] for v in logs),
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            output_hashes=output_hashes,
        ),
    )


def run_stage(args, out):
    """Verify inputs, run paired probes and repair conditions, and seal the output."""
    import torch
    import transformers

    stage = args.stage
    manifest = read(args.manifest)
    archive, model = verify_inputs(stage, manifest, args.inputs, args.probes)
    verify_stage(stage, out, model)
    seed = manifest["seed"]
    configure_device(seed)
    main_rows, paired = parse_lines(args.inputs), parse_lines(args.probes)
    assert len({(r["group"], r["id"]) for r in main_rows}) == len(main_rows)
    diagnostic_profile = verify_diagnostic_profile(stage, manifest, paired)
    started = utc()
    part = out / ".resume" / stage
    part.mkdir(parents=True, exist_ok=True)
    code = {p.name: sha(p) for p in (HERE / "infer.py", HERE / "decode.py", HERE / "contract.py")}
    identity = dict(
        stage=stage,
        manifest_sha256=sha(args.manifest),
        seed=seed,
        inputs_sha256=sha(args.inputs),
        probes_sha256=sha(args.probes),
        model=model,
        run_id=manifest["run_id"],
        code=code,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        diagnostic_profile=diagnostic_profile,
    )
    runtime = resume_stage(part, out, stage, identity)
    if runtime is None:
        return
    # One atomic file per item. A retry regenerates only the unfinished item.
    attempts = sorted(part.glob("attempt-*.json"))
    attempt = part / f"attempt-{len(attempts) + 1:04d}.json"

    def usage(complete):
        write(
            attempt,
            dict(
                start=started,
                last_checkpoint=utc(),
                seconds=time.perf_counter() - START,
                cpu_seconds=time.process_time(),
                uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                complete=complete,
            ),
        )

    usage(False)
    decoder = Decoder(archive, model)
    output_hashes = write_records(stage, out, part, decoder, paired, main_rows, usage)
    usage(True)
    logs = [read(p) for p in [*attempts, attempt]]
    save_runtime(runtime, decoder, identity, paired, logs, output_hashes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "test"))
    for key in ("manifest", "inputs", "probes", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    import fcntl  # Foreground inference runs on the course Linux server.

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Advisory kernel lock releases automatically if this foreground process exits abnormally.
    with (out / ("." + args.stage + ".lock")).open("a") as lockfile:
        fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_stage(args, out)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
