"""Jointly fine-tune the three text tasks. Only development scores select weights."""
import csv
import json
import random
from time import perf_counter

import numpy as np
import torch

from config import BATCH_SIZE, CLIP_NORM, EPOCHS, LEARNING_RATE, MODELS, OUTPUT, SEED
from experiments.baselines import answer_table
from experiments.files import read_rows, write_rows
from experiments.metrics import better, dev_rank, evaluate
from method.model import GridModel


def train_epoch(model, optimizer, inputs, targets, epoch):
    """One shuffled pass. Each batch produces one AdamW update."""
    model.network.train()
    order = list(range(len(inputs)))
    random.Random(SEED + epoch).shuffle(order)
    total_loss = 0.0
    updates = 0
    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start:start + BATCH_SIZE]
        batch = model.batch([inputs[i] for i in indices])
        # Ignore target padding in the token-level cross-entropy loss.
        labels = model.batch([targets[i] for i in indices], pad=-100)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.network(
                input_ids=batch,
                attention_mask=batch.ne(model.tokenizer.pad_token_id),
                labels=labels,
                use_cache=False,
            ).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.network.parameters(), CLIP_NORM, error_if_nonfinite=True)
        optimizer.step()
        total_loss += float(loss.detach()) * len(indices)
        updates += 1
    return total_loss / len(inputs), updates


def fit(key, training, dev, writer):
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    model = GridModel(key)
    inputs = model.encode([row["input"] for row in training])
    targets = model.encode([row["target"] for row in training], targets=True)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=LEARNING_RATE, fused=True)
    checkpoint = OUTPUT / "checkpoints" / f"{key}.pt"
    history = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        loss, updates = train_epoch(model, optimizer, inputs, targets, epoch)
        trained = perf_counter()
        texts = model.predict([row["input"] for row in dev])
        decoded = perf_counter()
        history.append(answer_table("dev", key, epoch, dev, texts))
        metrics = evaluate(dev, {row["id"]: text for row, text in zip(dev, texts, strict=True)})
        rank = dev_rank(metrics)
        writer.writerow([key, epoch, updates, loss, *rank, metrics["macro_f1"],
                         trained - start, decoded - trained])
        print(f"{key}  epoch {epoch:2}  loss {loss:.4f}  dev {rank[0]:.4f}", flush=True)
        if better(rank, best):
            best, best_epoch = rank, epoch
            torch.save(model.network.state_dict(), checkpoint)

    write_rows(OUTPUT / f"{key}.dev.jsonl.gz", history)
    repo, revision = MODELS[key]
    return dict(key=key, repo=repo, revision=revision, epoch=best_epoch, tie_break=best,
                parameter_count=sum(p.numel() for p in model.network.parameters() if p.requires_grad))


def train():
    training = read_rows(OUTPUT / "data/train.jsonl")
    dev = read_rows(OUTPUT / "data/dev.jsonl")
    (OUTPUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["model", "epoch", "updates", "loss", "dev_score", "generation",
                         "repair", "localization", "macro_f1", "train_seconds", "dev_seconds"])
        choices = [fit(key, training, dev, writer) for key in MODELS]

    # Starting with the smallest model settles exact ties in favor of fewer parameters.
    choices.sort(key=lambda c: (c["parameter_count"], c["repo"]))
    primary = choices[0]
    for candidate in choices[1:]:
        if better(candidate["tie_break"], primary["tie_break"]):
            primary = candidate
    selection = dict(primary=primary["key"], best_epochs={c["key"]: c["epoch"] for c in choices},
                     models=choices)
    (OUTPUT / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print("Selected", primary["repo"], "epoch", primary["epoch"])
