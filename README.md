# Same Weights, Better Moves
### Executor-Guided Beam Search for Grid Path Repair

[Algorithm 1](method/repair.py) · [Decoding rules](method/constraints.py) · [Experiments](#run-the-experiments) · [All six tables](results/TABLES.md)

**Can a small language model repair a route when it fails to notice its own mistakes?** On 6 × 6 grids, Flan-T5-base accepts 13 of its 18 failed drafts as valid. We give it the first error from a grid executor, constrain each beam to legal moves and execute the returned routes in score order. All rows below use the same epoch-27 weights.

| Method | Reached goal | Shortest route |
| --- | ---: | ---: |
| Direct generation | 22/40 | 22/40 |
| Model feedback and greedy repair | 22/40 | 22/40 |
| Executor feedback and greedy repair | 23/40 | 23/40 |
| Four beams, physical mask, grammar and execution-based selection | 39/40 | 38/40 |
| Same procedure with goal-gated EOS | **40/40** | **39/40** |

On 100 new layouts, the full system solves **80/80 regular** and **15/20 dense detour** tasks. On the five failures it keeps moving legally until the token budget runs out. These are paired results for a single training seed.

## How a route is repaired

Start with [`repair()`](method/repair.py). A draft is a space-separated string such as `up right right down right`. A world contains only the start, goal and wall coordinates.

1. [`execute()`](method/grid.py) walks the draft from the start. Keep a successful draft. On failure it returns the first bad step and its cause.
2. [`repair_prompt()`](method/repair.py) adds the draft and diagnosis to the [map description](method/prompts.py). The model gets one rewrite.
3. [`GridModel.beam_search()`](method/model.py) asks Transformers for four alternatives. [`Grammar.state()`](method/constraints.py) reads each beam's prefix, advances the position after a complete direction word and restricts the next token. The full rule permits the end-of-sequence token (EOS) only at the goal.
4. [`rank_and_select()`](method/repair.py) checks live routes in descending length-normalized score order. Submit the first to reach the goal, or the top route if all fail. Breadth-first search (BFS) supplies training targets and shortest-path distances for scoring. The decoder never receives a reference solution.

### See why selection matters

```bash
python run.py trace --id d8-test-g-0029 --rule both
```

This example uses the physical mask and grammar before adding the EOS guard. The original draft hits a wall on move 2. The model calls it valid and greedy rewriting repeats it. Beam 1 takes five legal steps and stops at `(1, 3)`, one row below the goal. Beam 2 takes `down right right up up right` and reaches `(0, 3)`. The executor submits beam 2.

## Run the experiments

The [configuration](config.py) sets model revisions, training settings, beam widths and seeds. Use Linux with a BF16-capable NVIDIA GPU. We used Python 3.10, PyTorch 2.6.0 with CUDA 12.4, Transformers 4.57.6 and an RTX A6000.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Run the commands below from the repository root in order. [`scripts/run-gpu`](scripts/run-gpu) selects one idle GPU and exposes it as `cuda:0`. Start with `CUDA_VISIBLE_DEVICES` unset. New runs write to `output/`. The links in the last column open the corresponding paper outputs in `results/`.

| Research question | Code and configuration | Command | Paper output |
| --- | --- | --- | --- |
| Which maps and tasks enter each split? (Table 5) | [Sampling quotas](data/build.py), [edits](data/edits.py) | `python run.py data` | [Split sizes](results/TABLES.md) |
| Which model and epoch work best on development data? (Figure 6) | [Joint training](experiments/train.py), [selection score](experiments/metrics.py) | `scripts/run-gpu python run.py train` | [Training curves](results/training.csv), [selected epochs](results/selection.json) |
| How well do the three models plan, verify and repair? (Tables 2, 6) | [Baseline predictions](experiments/baselines.py) | `scripts/run-gpu python run.py baselines` | [Questions and answers](results/predictions.jsonl.gz) |
| Can the model diagnose its own draft? (Section 5) | [Self vs. executor feedback](experiments/feedback.py) | `scripts/run-gpu python run.py feedback` | [Drafts and rewrites](results/feedback.jsonl) |
| What do masking, width and selection contribute? (Tables 1, 4) | [Paired decoder comparison](experiments/search.py) | `scripts/run-gpu python run.py search` | [Candidate pools](results/search.jsonl.gz) |
| Does changing the walls change the answer? (Section 11) | [Fixed draft and feedback](experiments/walls.py) | `scripts/run-gpu python run.py walls` | [Wall pairs](results/wall_pairs.jsonl) |
| Does the method generalize to unseen maps? (Table 3) | [Holdout](experiments/holdout.py), [random walks](experiments/walks.py) | `scripts/run-gpu python run.py holdout` | [100 maps](data/holdout.jsonl), [routes](results/holdout.jsonl) |

`python run.py tables` prints the [paper tables](results/TABLES.md) from saved predictions. Use `python run.py tables --results output` after a fresh run. The same `--results` option works with `trace`. Both commands use only the Python standard library.

### Data and training

- The data stage downloads four [PPNL single-goal map files](https://github.com/MohamedAghzal/llms-as-path-planners/tree/5fd0376fc50ae9860bc986085165ebac5675fd44/ppnl-spatial-temporal-reasoning/data-synthesis/environments_init_goal_sg). [The sampler](data/inventory.py) keeps unique layout/start/goal triples and assigns entire obstacle layouts to a split. Class A admits a fixed-axis path, B requires interleaving moves at Manhattan distance and C requires a detour.
- Each model trains on 4,000 mixed examples for 30 epochs with seed 405106, batch size 32 and AdamW at 0.0002. Every epoch is scored on 200 development examples. Generation success, verification and repair success have equal weight. Verification averages macro-F1 and first-error localization. Training saves the best checkpoint of each model in `output/checkpoints/`.
- Frozen holdout maps use seed 20261205 and exclude 832 known obstacle layouts. `python -m data.holdout` regenerates them in `output/holdout_maps.jsonl`. The random-walk comparison uses 200 trials per board and up to four walks of 64 steps per trial.
- For offline runs, `PPNL_RAW` can point to the four JSON files, and `P6_WEIGHTS` to a directory of pretrained Hugging Face snapshots named `small/`, `base/` and `bart/`. Fine-tuned checkpoint files are generated by training.

### Reading the results

Tables 1 and 4 count 96 failed candidates per edit setting, comprising 64 repair prompts and 32 invalid verification candidates. Tables 2 and 6 report the 64 native repair prompts separately. The [metric definitions](experiments/metrics.py) distinguish a legal route from one that reaches the goal and one that does so in the minimum number of steps.

The five rules in Table 4 are `plain` (no mask), `grammar` (direction words), `physical` (block illegal moves), `both` (grammar and physical mask) and `goal_eos` (both plus the stopping rule). Each top-1 and selected comparison uses the same four candidates. The one-beam comparisons were added after the initial four-beam experiments.

```bash
python run.py trace --id d8-test-g-0011
python run.py trace --id stress-C-03
python run.py trace --id stress-C-12
```

These are the boundary error, successful detour and cycling failure from Section 10. For short examples of individual rules, see the [planning tests](tests/test_planning.py).
