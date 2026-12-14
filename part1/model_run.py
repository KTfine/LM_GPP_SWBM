"""Pilot, joint fine-tuning and post-selection inference for the frozen Part 1 data."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

START = time.perf_counter()
import numpy as np
import torch
import transformers
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import scoring

ROOT = Path(__file__).resolve().parent
SEED = 405106
BATCH = 32
DECODE = 64
LR = 0.0002
# Retained in the config schema. All formal models train to the common epoch cap.
PATIENCE = 31
TASKS = ["generate", "verify", "repair"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def atomic_save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def predictions(path, rows, texts):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps({"id": row["id"], "prediction": text},
                                      ensure_ascii=False) + "\n" for row, text in zip(rows, texts)))
    tmp.replace(path)


class Experiment:
    def __init__(self, key):
        self.weight_dir = ROOT / "weights" / key
        self.source = json.loads((self.weight_dir / "source.json").read_text())
        verified = json.loads((ROOT / "source_check.json").read_bytes())["sources"][key]
        assert sha(self.weight_dir / "source.json") == verified["manifest_sha256"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.weight_dir, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.weight_dir, local_files_only=True).cuda()
        self.params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def encode(self, rows, labels=False):
        args = {"text_target" if labels else "text": [r["target" if labels else "input"] for r in rows]}
        values = self.tokenizer(**args, truncation=False, padding=False)["input_ids"]
        lengths = [len(v) for v in values]
        cap = DECODE if labels else min(512, self.tokenizer.model_max_length)
        if max(lengths) > cap:
            raise ValueError(f"Maximum observed {max(lengths)} exceeds {cap}")
        return values, {"max": max(lengths), "min": min(lengths),
                        "p95": float(np.percentile(lengths, 95)), "truncated": 0}

    def batch(self, data, idx, pad):
        width = math.ceil(max(len(data[i]) for i in idx) / 8) * 8
        return torch.tensor([data[i] + [pad] * (width - len(data[i])) for i in idx], device="cuda")

    def train_pass(self, optimizer, xs, ys, order):
        """One pass over shuffled examples. Each batch produces one weight update."""
        self.model.train()
        total_loss = total_norm = 0.
        steps = 0
        for j in range(0, len(order), BATCH):
            idx = order[j:j + BATCH]
            x = self.batch(xs, idx, self.tokenizer.pad_token_id)
            # Cross-entropy ignores -100, so label padding adds no training loss.
            y = self.batch(ys, idx, -100)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = self.model(input_ids=x, attention_mask=x.ne(self.tokenizer.pad_token_id),
                                  labels=y, use_cache=False).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_norm += float(norm)
            total_loss += float(loss.detach()) * len(idx)
            steps += 1
        torch.cuda.synchronize()
        return total_loss / len(order), total_norm / steps, steps

    @torch.inference_mode()
    def decode(self, xs):
        self.model.eval()
        result = []
        for j in range(0, len(xs), BATCH):
            idx = list(range(j, min(j + BATCH, len(xs))))
            x = self.batch(xs, idx, self.tokenizer.pad_token_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model.generate(input_ids=x, attention_mask=x.ne(self.tokenizer.pad_token_id),
                                          max_new_tokens=DECODE, min_length=0, num_beams=1,
                                          do_sample=False, early_stopping=False,
                                          no_repeat_ngram_size=0, repetition_penalty=1.,
                                          forced_bos_token_id=None, forced_eos_token_id=None)
            result.extend(self.tokenizer.batch_decode(out, skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False))
        torch.cuda.synchronize()
        return result


def rng_state():
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def subset(rows, n):
    """Deterministic pilot subset touching all task types; always draw from train/dev."""
    rng = random.Random(SEED)
    groups = [[r for r in rows if r["task"] == t and not r.get("generation_pair_id")]
              for t in TASKS]
    for group in groups:
        rng.shuffle(group)
    verify = groups[1]
    valid = [r for r in verify if r["target"] == "valid"]
    invalid = [r for r in verify if r["target"] != "valid"]
    groups[1] = [r for pair in zip(valid, invalid) for r in pair]
    sample = []
    for i in range(n):
        sample.append(groups[i % len(groups)][i // len(groups)])
    return sample


class TrainingData(NamedTuple):
    train_inputs: list
    train_targets: list
    dev_inputs: list
    dev_rows: list


def training_splits():
    """Only train and dev may enter the training loop."""
    dataset = ROOT / "data"
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    assert manifest["mode"] == "frozen" and manifest["protocol"] == "abc-cross-v1-diag8"
    train_file = dataset / "train.jsonl"
    dev_file = dataset / "dev.jsonl"
    train, dev = read_jsonl(train_file), read_jsonl(dev_file)
    data_hashes = {"train": sha(train_file), "dev": sha(dev_file)}
    assert all(manifest["sha256"][name] == digest for name, digest in data_hashes.items())
    assert len(train) == 4000 and len(dev) == 200 and len({r["id"] for r in train + dev}) == 4200
    assert manifest["acceptance_and_scoring_sha256"]["scoring.py"] == sha(ROOT / "scoring.py")
    return train, dev, data_hashes


def check_target_encoding(tokenizer, rows, token_ids):
    """Catch tokenizer changes that alter a direction or a verifier answer."""
    targets = tokenizer.batch_decode(token_ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
    for row, decoded in zip(rows, targets, strict=True):
        original = row["target"]
        if row["task"] == "verify":
            actual = scoring.parse_diagnosis(decoded)
            matches = actual[0] != "unparseable" and actual == scoring.parse_diagnosis(original)
        else:
            matches = original.split() == decoded.split()
        if not matches:
            raise ValueError(f"Target roundtrip: {original!r} -> {decoded!r}")


def prepare_training(exp, pilot, epochs, root):
    """Measure all lengths, even when the pilot trains on only a small subset."""
    train, dev, data_hashes = training_splits()
    train_inputs, src_train = exp.encode(train)
    train_targets, tgt_train = exp.encode(train, labels=True)
    dev_targets, tgt_dev = exp.encode(dev, labels=True)
    dev_inputs, src_dev = exp.encode(dev)
    if pilot:
        check_target_encoding(exp.tokenizer, train, train_targets)
        check_target_encoding(exp.tokenizer, dev, dev_targets)
        train = subset(train, 192)
        dev = subset(dev, 30)
        train_inputs, _ = exp.encode(train)
        train_targets, _ = exp.encode(train, labels=True)
        dev_inputs, _ = exp.encode(dev)

    conf = {
        "protocol": "abc-cross-v1-diag8", "initialization": "original pretrained revision",
        "source": exp.source, "seed": SEED, "batch": BATCH, "decode_max_new_tokens": DECODE,
        "lr": LR, "epoch_cap": epochs, "patience": PATIENCE,
        "parameter_count": exp.params, "model_class": type(exp.model).__name__,
        "optimizer": "AdamW fused, wd=0.01, constant lr, global norm clip 1",
        "dtype": "fp32 parameters + bf16 autocast", "data_hashes": data_hashes,
        "data_manifest_sha256": sha(ROOT / "data" / "manifest.json"),
        "lengths_no_truncation": {"train_input": src_train, "train_target": tgt_train,
                                  "dev_input": src_dev, "dev_target": tgt_dev},
        "train_counts": dict(Counter(r["task"] for r in train)),
        "dev_counts": dict(Counter(r["task"] for r in dev)),
    }
    cfg = root / "config.json"
    if cfg.exists() and conf != json.loads(cfg.read_text()):
        raise ValueError("configuration differs from the existing run")
    atomic_json(cfg, conf)
    return TrainingData(train_inputs, train_targets, dev_inputs, dev), sha(cfg)


def restore_checkpoint(path, exp, optimizer, config_hash):
    saved = torch.load(path, weights_only=False, map_location="cpu")
    assert saved["config_sha256"] == config_hash
    exp.model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"])
    return saved["status"]


def train_epoch(epoch, data, exp, optimizer, root, pilot):
    """Update on the shuffled training set, then score predictions on development."""
    order = list(range(len(data.train_inputs)))
    random.Random(SEED + epoch).shuffle(order)
    if pilot:
        probe = next(p for p in exp.model.parameters() if p.ndim == 2)
        first_weights = probe[:128].detach().clone()

    start = time.perf_counter()
    loss, norm, steps = exp.train_pass(optimizer, data.train_inputs, data.train_targets, order)
    if pilot:
        delta = float((probe[:128] - first_weights).detach().abs().max())
        assert delta > 0
    trained = time.perf_counter()
    texts = exp.decode(data.dev_inputs)
    decoded = time.perf_counter()
    metrics = scoring.evaluate(data.dev_rows, texts)
    predictions(root / f"dev_{epoch:02}.jsonl", data.dev_rows, texts)

    train_seconds = trained - start
    decode_seconds = decoded - trained
    record = dict(epoch=epoch, loss=loss, mean_unclipped_grad_norm=norm, updates=steps,
                  presentations=len(order), train_s=train_seconds, decode_s=decode_seconds,
                  train_per_s=len(order) / train_seconds, decode_per_s=len(data.dev_rows) / decode_seconds,
                  metrics=metrics)
    if pilot:
        record["max_weight_delta_probe"] = delta
    return record


def save_epoch_weights(root, model, epoch, metrics, status, pilot):
    """Save each formal epoch and identify the best checkpoint by development score."""
    epoch_path = root / f"epoch_{epoch:02}.pt"
    if not pilot:
        atomic_save(epoch_path, model.state_dict())
    if scoring.better(metrics, status["best"]):
        status.update(best=metrics, best_epoch=epoch)
        best_path = root / f"best_{epoch:02}.pt"
        if pilot:
            atomic_save(best_path, model.state_dict())
        elif not best_path.exists():
            os.link(epoch_path, best_path)
    if metrics["score"] > status["best_score"] + 1e-12:
        status.update(best_score=metrics["score"], stale=0)
    else:
        status["stale"] += 1


def verify_pilot_restore(root, exp, optimizer, data, config_hash, pilot_epoch):
    """Reload the pilot checkpoint, reproduce its predictions and try one more update."""
    status = restore_checkpoint(root / "latest.pt", exp, optimizer, config_hash)
    restored = exp.decode(data.dev_inputs)
    recorded = read_jsonl(root / "dev_01.jsonl")
    assert [r["id"] for r in data.dev_rows] == [r["id"] for r in recorded]
    texts = [r["prediction"] for r in recorded]
    steps = pilot_epoch["updates"]
    assert restored == texts and status["updates"] == steps
    assert all(p["step"].item() == steps for p in optimizer.state.values() if "step" in p)
    update_check = exp.train_pass(optimizer, data.train_inputs, data.train_targets, list(range(BATCH)))
    assert math.isfinite(update_check[0]) and update_check[1] > 0
    example = {key: data.dev_rows[0][key] for key in ("id", "task", "input", "target")}
    example["prediction"] = restored[0]
    atomic_json(root / "restore_check.json", {
        "identical_all_predictions": True, "all_train_dev_targets_semantically_roundtripped": True,
        "max_weight_delta_probe": pilot_epoch["max_weight_delta_probe"], "count": len(restored),
        "resumed_step_loss_grad_updates": update_check, "example": example, "score": pilot_epoch["metrics"]["score"],
    })


def run(args, exp, started, root):
    pilot = args.mode == "pilot"
    data, config_hash = prepare_training(exp, pilot, args.epochs, root)
    optimizer = torch.optim.AdamW(exp.model.parameters(), lr=LR, fused=True)
    latest = root / "latest.pt"
    if latest.exists():
        status = restore_checkpoint(latest, exp, optimizer, config_hash)
    else:
        status = {"epoch": 0, "best_epoch": None, "best": None, "best_score": -1.,
                  "stale": 0, "updates": 0, "presentations": 0, "elapsed": 0.0, "history": []}
    resumed_time = status["elapsed"]
    for epoch in range(status["epoch"] + 1, args.epochs + 1):
        row = train_epoch(epoch, data, exp, optimizer, root, pilot)
        metrics = row["metrics"]
        save_epoch_weights(root, exp.model, epoch, metrics, status, pilot)
        status.update(epoch=epoch, updates=status["updates"] + row["updates"],
                      presentations=status["presentations"] + row["presentations"])
        status["history"].append(row)
        status["elapsed"] = resumed_time + time.perf_counter() - started
        atomic_save(latest, {"model": exp.model.state_dict(), "optimizer": optimizer.state_dict(),
                             "rng": rng_state(), "status": status, "config_sha256": config_hash})
        atomic_json(root / "status.json", status)
        print(json.dumps({k: v for k, v in row.items() if k != "metrics"}), metrics["tie_break"], flush=True)
        if pilot:
            break
    if pilot:
        verify_pilot_restore(root, exp, optimizer, data, config_hash, status["history"][0])
    status["stop_reason"] = "pilot completed" if pilot else "common epoch cap"
    status["elapsed"] = resumed_time + time.perf_counter() - started
    atomic_json(root / "status.json", status)


def infer(args, exp, root):
    lock = json.loads((ROOT / "selection.json").read_text())
    train_dir = ROOT / "runs" / args.key
    epoch = lock["best_epochs"][args.key]
    assert epoch == json.loads((train_dir / "status.json").read_text())["best_epoch"]
    ckpt = train_dir / f"best_{epoch:02}.pt"
    selected = next(c for c in lock["models"] if c["key"] == args.key)
    assert lock["locked_utc"] and sha(ckpt) == selected["checkpoint_sha256"]
    exp.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    freeze = json.loads((ROOT/"data"/"manifest.json").read_bytes())
    known = {}
    for split in (["test", "ood", "diagnostic", "gen_diagnostic"] if args.key == lock["primary"] else ["test"]):
        path = ROOT / "data" / (split + ".jsonl")
        assert sha(path) == freeze["sha256"][split]
        rows = read_jsonl(path)
        fresh = [r for r in rows if r["input"] not in known]
        x, lengths = exp.encode(fresh)
        tic = time.perf_counter()
        known.update({r["input"]: text for r, text in zip(fresh, exp.decode(x))})
        texts = [known[r["input"]] for r in rows]
        predictions(root / (split + ".jsonl"), rows, texts)
        print(split, len(rows), "new_decodes", len(fresh), lengths, time.perf_counter()-tic, flush=True)
    if args.key == lock["primary"]:
        auxiliary = ROOT/"data_preview/gen_diagnostic.jsonl"
        rows = read_jsonl(auxiliary)
        assert len(rows) == 16 and all(r["task"] == "generate" for r in rows)
        x, _ = exp.encode(rows)
        texts = exp.decode(x)
        dest = root/"dev_gen_diagnostic.jsonl"
        predictions(dest, rows, texts)
        atomic_json(root/"dev_gen_diagnostic_provenance.json", dict(
            dataset=auxiliary.relative_to(ROOT).as_posix(), data_sha256=sha(auxiliary),
            primary=args.key, checkpoint_sha256=selected["checkpoint_sha256"], locked_utc=lock["locked_utc"],
            completed_utc=datetime.now(timezone.utc).isoformat(),
            predictions_sha256=sha(dest), decoded=len(rows), source_revision=selected["revision"]))
        print("dev_gen_diagnostic",len(rows),"new_decodes",len(rows),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "train", "infer"])
    parser.add_argument("key", choices=["small", "base", "bart"])
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    assert 1 <= args.epochs <= 30
    assert torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    started = START
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    base = {"pilot":"pilots","train":"runs","infer":"predictions"}[args.mode]
    root = ROOT / base / args.key
    root.mkdir(exist_ok=True, parents=True)
    if (root / "runtime.json").exists():
        raise RuntimeError("run already finished; see runtime.json")
    exp = Experiment(args.key)
    if args.mode == "infer":
        infer(args, exp, root)
    else:
        if args.mode == "train":
            budget = json.loads((ROOT / "fixed_protocol.json").read_bytes())
            expected = {"training_epochs": args.epochs, "seed": SEED, "early_stopping": False,
                        "legacy_config_patience_value": PATIENCE,
                        "effective_batch": BATCH, "learning_rate": LR, "max_new_tokens": DECODE}
            assert all(budget[k] == v for k, v in expected.items())
        run(args, exp, started, root)
    runtime = {"wall_seconds_this_invocation":time.perf_counter()-started,
               "gpu_uuid":os.environ["CUDA_VISIBLE_DEVICES"], "gpu":torch.cuda.get_device_name(),
               "total_mib":torch.cuda.get_device_properties(0).total_memory / 2**20,
               "peak_allocated_mib":torch.cuda.max_memory_allocated() / 2**20,
               "peak_reserved_mib":torch.cuda.max_memory_reserved() / 2**20,
               "torch":str(torch.__version__), "transformers":transformers.__version__,
               "python":platform.python_version(), "cuda":torch.version.cuda}
    atomic_json(root / "runtime.json", runtime)
    print(json.dumps(runtime), flush=True)


if __name__ == "__main__":
    main()
