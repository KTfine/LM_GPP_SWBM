# Reproducing the results

## Offline replay

Use Python 3.10+ in the repository root. No CUDA, model downloads or third-party Python packages are needed for these checks.

```bash
python -B -m unittest discover -s tests -v
python -B scripts/verify_results.py
python -B scripts/trace.py d8-test-g-0011
python -B supplementary/map_audit.py
```

The replay independently walks routes, scores all 90 development tables and 664 formal answers, and checks the reported checkpoint. It then verifies the 336 feedback records, ranked repairs, wall pairs and 100 holdout maps. The map audit regenerates the holdout from its seed and the excluded layouts.

## Full run

Use a fresh checkout on Linux with Bash, `curl`, `flock`, Python 3.10 and an NVIDIA GPU. The recorded run used PyTorch 2.6.0 with CUDA 12.4. The three models save each epoch plus optimizer state for resumption. Allow at least 60 GiB free for weights, intermediate states and predictions. Use an environment in which the installed CUDA build matches the driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
bash scripts/run_pipeline.sh all
python -B scripts/verify_results.py --results output/results
```

The launcher reads `nvidia-smi`, acquires a lock on an idle GPU and maps it to `cuda:0`. Start with `CUDA_VISIBLE_DEVICES` unset. Each experiment runs in the foreground through `scripts/run-gpu`. The stage runner waits when no device is free. On the shared course server, activate the course environment and export `P6_PROJECT_ROOT` with the absolute path of the project containing the shared launcher. This ensures students share the same GPU locks. On a standalone machine the default is the checkout root.

Network access is needed for the five pinned grid inputs and the original model snapshots. For an offline run, point `PPNL_RAW` to an existing directory of the five verified upstream files. Place verified snapshots and their `source.json` files in `part1/weights/{small,base,bart}`. [preflight.py](part1/preflight.py) checks their revisions and hashes.

## Stages and files

Use `bash scripts/run_pipeline.sh STAGE` to execute one stage. Work in the same checkout and finish the earlier stages first.

| Stage | Main outputs | Integrity check |
|---|---|---|
| `train` | `part1/runs/`, `part1/selection.json`, `part1/predictions/` | Six frozen data splits, three pilots, 90 scored development tables and the selected weights |
| `feedback` | `part1/handoff.json`, `part2/results/`, `part2/handoff.json` | Development lock, initial drafts, one-round decisions and final trajectories |
| `search` | `advanced/inputs/`, `advanced/results/` | Development lock, prompt alignment, beam scores, wall pairs and selected ranks |
| `ablation` | `advanced/greedy_diag8/results/` | Identical prompts and decoding rules, one sequence versus four |
| `holdout` | `supplementary/predictions.jsonl`, `supplementary/summary.json` | Regenerated layouts and an independent route grader |

Run `python -B scripts/export_results.py` after the five stages. The exporter writes to `output/results/`, leaving the checked-in [results](results) intact. A full `all` run includes this step. To resume an interrupted run, repeat its stage in the same checkout with the same configuration. Use a new checkout for a separate experiment.

## Reading the evidence

| File in `results/` | Contents |
|---|---|
| [training.csv](results/training.csv) | Per-epoch loss, update count, development metrics and timings |
| [selection.json](results/selection.json) | Model revisions, selected epochs, development prediction digests and checkpoint digests |
| [predictions.jsonl.gz](results/predictions.jsonl.gz) | Question metadata and verbatim model answers, grouped by split, model and epoch |
| [feedback.jsonl](results/feedback.jsonl) | Original draft and final texts from both feedback branches |
| [search.jsonl.gz](results/search.jsonl.gz) | Prompts, single-sequence outputs and live or inactive ranked candidates |
| [wall_pairs.jsonl](results/wall_pairs.jsonl) | Matched grids, common draft and candidate pools |
| [holdout.jsonl](results/holdout.jsonl) | Fresh drafts and repairs on 100 independent maps |
| [summary.json](results/summary.json) | Counts recomputed from the released answers |
| [resources.json](results/resources.json) | Runtime environment and measured GPU process seconds by stage |

Times cover pilot, training with development evaluation, formal inference, feedback, search and single-sequence ablations. The independent holdout was scored separately and is excluded from these timing totals. Waiting for free cards is also excluded. Different devices or libraries can change numerical scores and timings. Compare question IDs, answers and route outcomes first.

The [training protocol](part1/fixed_protocol.json) fixes the budget at 30 epochs. The same 4,000 examples and seed 405106 are used for each model. Checkpoints, optimizer states, machine-specific paths and logs stay in the local run directory.
