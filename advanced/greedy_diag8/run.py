"""Single-hypothesis repair ablation on the frozen abc-cross-v1-diag8 drafts."""

import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
from infer import (
    bind_model,
    configure_device,
    parse_lines,
    read,
    sha,
    utc,
    validate_request,
    verify_inputs,
    write,
)

ARMS = ("plain", "physical", "grammar", "both", "goal_eos")


def generate_one(model, batch, mask, policy, options, world, execute):
    """Emit one greedy answer and record its actual stopping condition."""
    import torch

    torch.cuda.synchronize()
    before = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = model.model.generate(
            input_ids=batch, attention_mask=mask, logits_processor=[policy] if policy else [], **options
        )
    assert tokens.shape[0] == 1
    ids = tokens[0].tolist()
    text = model.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - before
    eos = ids[-1] == model.tokenizer.eos_token_id
    assert eos or len(ids) == options["max_new_tokens"] + 1
    return dict(
        text=text,
        token_ids=ids,
        termination="eos" if eos else "limit",
        seconds=seconds,
        execution=execute(world, text.split()),
    )


def compare_rules(index, model, prompt, world, enc, pieces, options, execute):
    """Use the same token constraints as beam search with a single active sequence."""
    from decode import constraint

    tok = model.tokenizer
    inputs, _ = model.encode([{"input": prompt}])
    batch = model.batch(inputs, [0], tok.pad_token_id)
    mask = batch.ne(tok.pad_token_id)
    results = {}
    offset = index % len(ARMS)
    for arm in ARMS[offset:] + ARMS[:offset]:
        policy = constraint(arm + "4", world, tok, enc, pieces)
        results[arm] = generate_one(model, batch, mask, policy, options, world, execute)
    return results


def run(stage, out):
    import torch
    import transformers
    from decode import action_encodings, check_rules, physical_pieces

    started = time.perf_counter()
    inputs = PARENT / "inputs"
    manifest_path = inputs / (stage + ".manifest.json")
    # Bind this run to the exact code, model and inputs of its four-beam partner.
    reference = read(PARENT / "results" / (stage + ".runtime.json"))
    assert sha(manifest_path) == reference["binding"]["manifest_sha256"]
    source_hashes = reference["binding"]["code"]
    for filename in ("infer.py", "decode.py", "contract.py"):
        assert sha(PARENT / filename) == source_hashes[filename]
    source = inputs / (stage + ".jsonl")
    manifest = read(manifest_path)
    archive, selected = verify_inputs(stage, manifest, source, inputs / (stage + ".probes.jsonl"))
    assert selected == reference["model"]
    configure_device(manifest["seed"])
    model, model_run, execute, feedback, render = bind_model(archive, selected)
    tok = model.tokenizer
    enc, pieces = action_encodings(tok), physical_pieces(tok)
    check_rules(tok, enc, pieces, execute)
    options = dict(
        num_beams=1,
        num_return_sequences=1,
        do_sample=False,
        min_length=0,
        max_new_tokens=model_run.DECODE,
        early_stopping=False,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
    )
    assert options["max_new_tokens"] == 64
    binding = dict(
        manifest_sha256=sha(manifest_path),
        inputs_sha256=sha(source),
        code_sha256=sha(Path(__file__)),
        model=selected,
        reference_code=source_hashes,
        options=options,
        arms=list(ARMS),
        seed=manifest["seed"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    if stage == "test":
        dev = read(out / "dev.runtime.json")
        assert (
            dev["binding"]["code_sha256"] == binding["code_sha256"] and dev["binding"]["model"] == selected
        )
        assert dev["binding"]["reference_code"] == source_hashes
        assert dev["output_sha256"] == sha(out / "dev.jsonl")
    cache = out / ".resume" / stage
    cache.mkdir(parents=True, exist_ok=True)
    stamp = cache / "binding.json"
    if stamp.exists():
        assert read(stamp) == binding
    else:
        assert not any(cache.iterdir())
        write(stamp, binding)
    path = out / (stage + ".jsonl")
    runtime = out / (stage + ".runtime.json")
    if runtime.exists():
        assert read(runtime)["output_sha256"] == sha(path)
        return
    rows = parse_lines(source)
    start = utc()
    tmp = path.with_suffix(".tmp")
    with torch.inference_mode(), tmp.open("wb") as stream:
        for i, row in enumerate(rows):
            prompt, world = row["prompt"], row["world"]
            validate_request(world, row["draft"], prompt, row["feedback"], execute, feedback, render)
            item_file = cache / f"{i:04d}.json"
            if not item_file.exists():
                arms = {}
                if prompt is not None:
                    arms = compare_rules(i, model, prompt, world, enc, pieces, options, execute)
                write(item_file, dict(id=row["id"], group=row["group"], arms=arms))
            stream.write(item_file.read_bytes())
            if (i + 1) % 40 == 0 or i + 1 == len(rows):
                print(stage, i + 1, "/", len(rows), flush=True)
    tmp.replace(path)
    write(
        runtime,
        dict(
            binding=binding,
            start=start,
            finish=utc(),
            output_sha256=sha(path),
            wall_seconds_this_attempt=time.perf_counter() - started,
            eos_id=tok.eos_token_id,
            decoder_start_id=model.model.config.decoder_start_token_id,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test"])
    stage = parser.parse_args().stage
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / (stage + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(stage, out)
