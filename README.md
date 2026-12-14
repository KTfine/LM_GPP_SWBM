# Grid path planning with language models

**Can a language model find a route, recognize a mistake and repair it?** We study these three tasks on 6 × 6 grids. A fine-tuned Flan-T5-base reaches the goal on **22 of 40** regular test maps. Giving it the first error and decoding greedily raises this to **23**. Four-beam search with movement constraints, a goal-dependent stop rule and executor selection reaches **40**, including **39 shortest routes**.

The distinction matters. The first number measures the model's independent planning. The last measures the whole system, including the grid rules supplied at inference time.

## Try one question

Python 3.10 or later is enough to inspect the saved predictions and recompute the results. These commands run offline on CPU.

```bash
python scripts/trace.py d8-test-g-0029
python scripts/trace.py d8-test-g-0029 --arm goal_eos4
python scripts/verify_results.py
python -m unittest discover -s tests -v
```

On this map, the first move goes up to `(0, 0)`. The second move goes right into a wall. The model calls the draft valid. The executor identifies the collision, but greedy repair repeats the draft.

```text
   0 1 2 3 4 5
0  . # . G . .      S  start
1  S # . . . .      G  goal
2  . . . # . .      #  wall
3  # . . . . .
4  . . . . . .
5  . . # . . .
```

| Plain beam rank | Candidate | Outcome |
|---:|---|---|
| 1 | `up right right down right` | Hits a wall on move 2 |
| 2 | `down right right right up up` | Hits a wall on move 4 |
| 3 | `down right right up right` | Ends one cell below the goal |
| **4** | **`down right right up up right`** | **Reaches the goal in six moves** |

The correct path was already in the candidate pool. Executing the candidates in score order lets the system recover it. The second trace shows what happens when the same model also receives constraints during generation.

## Follow the code

| Stage | Start here | What crosses the boundary |
|---|---|---|
| 1. Build examples | [data_build.py](part1/data_build.py) · [grid.py](part1/grid.py) | A map becomes a prompt and a target. BFS provides the reference length. |
| 2. Train and select | [fit_and_evaluate.sh](part1/fit_and_evaluate.sh) · [model_run.py](part1/model_run.py) · [select_model.py](part1/select_model.py) | Three models train independently. Development predictions select one checkpoint and its drafts. |
| 3. Give feedback | [part2/run.py](part2/run.py) | `infer_row` compares the unchanged draft, self-check and executor feedback. Each branch gets at most one rewrite. |
| 4. Search for repairs | [infer.py](advanced/infer.py) · [decode.py](advanced/decode.py) | Each failed draft receives the same repair prompt under seven search conditions. The executor grades the ranked candidates. |
| 5. Separate the effects | [greedy_diag8](advanced/greedy_diag8) | Compare a single sequence, the first of four, and the first successful candidate among the same four. |
| 6. Test new layouts | [supplementary](supplementary) | Generate fresh drafts with frozen weights on 80 regular and 20 long-detour maps. |

Only stage 2 updates parameters. Each later stage loads the selected checkpoint, checks its digest and matches records by question ID. For an end-to-end walkthrough, see [the code guide](WALKTHROUGH.md).

## Results

### Which checkpoint?

Every model sees the same 4,000 examples per epoch, mixing 1,200 generation, 1,600 verification and 1,200 repair questions. We score each of 30 epochs on 200 development examples. Training loss updates the weights. The [development score](part1/SCORING.md) determines the chosen epoch. The four rightmost columns below are held-out results.

| Model | Epoch | Dev score | Generate | Verify macro-F1 | Locate first error | Repair |
|---|---:|---:|---:|---:|---:|---:|
| Flan-T5-small | 26 | 0.4996 | 14/40 | 0.686 | 12/32 | 41/64 |
| **Flan-T5-base** | **27** | **0.6416** | **22/40** | **0.670** | **12/32** | **41/64** |
| BART-base | 29 | 0.4595 | 15/40 | 0.619 | 7/32 | 39/64 |

[Training curves as CSV](results/training.csv) · [Selected checkpoints](results/selection.json) · [Runtime measurements](results/resources.json)

### Where do the gains come from?

All rows use the same 40 initial drafts. The executor keeps the 22 successful drafts and sends the other 18 for repair. The self-check condition uses the model's own diagnosis and solves 22/40. The last two columns measure repair on 96 paired invalid drafts, with 32 shared valid controls scored separately.

| Method | Generate | Single error | Double error |
|---|---:|---:|---:|
| Initial draft | 22/40 | 0/96 | 0/96 |
| Executor feedback and greedy repair | 23/40 | 64/96 | 63/96 |
| Four beams, highest model score | 23/40 | 65/96 | 64/96 |
| Same four, first successful candidate | 29/40 | 83/96 | 81/96 |
| Also block collisions and out-of-bounds moves | 38/40 | 95/96 | 93/96 |
| Also require canonical direction words | 39/40 | 95/96 | 95/96 |
| Also allow EOS only at the goal | **40/40** | **96/96** | **96/96** |

With direction and movement constraints held fixed, the single-sequence decoder solves 27/40. Returning the highest-ranked of four solves 33/40. Selecting the first successful route in those same pools solves 39/40. This separates the benefit of search from the benefit of execution after generation.

### Does the system generalize?

| Independent maps | Arrived | Shortest |
|---|---:|---:|
| Regular | 80/80 | 70/80 |
| Long detours | 15/20 | 11/20 |

These are single-seed measurements. The stress set exposes a limitation. Blocking illegal moves cannot prevent legal loops, and reaching the goal before the 64-token limit is still uncertain. A separate paired test changes the walls while holding the endpoints fixed. With plain four-beam search and executor selection, both members are solved in only 3 of 8 pairs.

[Full scores](results/summary.json) · [Feedback by question](results/feedback.jsonl) · [Wall pairs](results/wall_pairs.jsonl) · [Independent predictions](results/holdout.jsonl)

## Reproduce the experiment

See [REPRODUCE.md](REPRODUCE.md) for a clean GPU run and the output layout. The [data design](part1/DATA_DESIGN.md) describes the split, independent map checks and paired controls. The grid source is [PPNL](https://github.com/MohamedAghzal/llms-as-path-planners). All model revisions are pinned in [fetch_models.py](part1/fetch_models.py).
