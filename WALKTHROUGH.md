# Follow one question through the code

Run `python scripts/trace.py d8-test-g-0011` from the repository root. Start at row 3, column 4. The goal is at row 4, column 0. The draft moves down once and left five times.

```text
Step       0       1       2       3       4       5        6
Action   start   down    left    left    left    left     left
Cell     (3,4) → (4,4) → (4,3) → (4,2) → (4,1) → (4,0) → (4,-1)
                                                   goal    outside
```

This question is held out. The training steps below explain how the model learns the same task format on other maps.

## 1. Who writes the target?

In [grid.py](part1/grid.py), `shortest` expands cells in order of distance. Since each move costs one, the first route reaching the goal is shortest. `execute` instead follows a supplied route until the first error or the end. On move six it records the attempted cell and leaves the last legal position unchanged.

In [data_build.py](part1/data_build.py), `render` builds the prompt. `complete` assigns the target. Generation and repair use a reference route. Verification uses a diagnosis. The target stays separate from the prompt.

## 2. Where do parameters change?

Follow [fit_and_evaluate.sh](part1/fit_and_evaluate.sh) → [launch.sh](part1/launch.sh) → [run-gpu](scripts/run-gpu) → [model_run.py](part1/model_run.py).

| Function | What to look for |
|---|---|
| `main` | Selects the model and dispatches `pilot`, `train` or `infer`. |
| `Experiment.__init__` | Loads the tokenizer and encoder-decoder model from one pinned snapshot. |
| `prepare_training` | Converts prompts and targets into separate token lists. The pilot also checks target round trips. |
| `run` | Creates AdamW, restores an interrupted run if needed and iterates through the epochs. |
| `train_epoch` | Shuffles the training IDs, runs one pass and then generates development predictions. |
| `train_pass` | Pads a batch of 32. The attention mask hides input padding. Label padding is -100 so cross-entropy ignores it. Backpropagation computes gradients, clipping limits their norm, and `optimizer.step()` updates the weights. |
| `decode` | Generates without gradients. The model sees only the prompt. |
| `save_epoch_weights` | Saves the epoch state. The training loop separately saves optimizer and random state for resumption. |

An epoch contains 4,000 / 32 = 125 updates. The formal run completes 3,750 updates per model. The [training CSV](results/training.csv) contains one row per model and epoch.

## 3. Which answers get passed forward?

[select_model.py](part1/select_model.py) recomputes all development scores by ID. The selected checkpoint is Flan-T5-base at epoch 27. `infer` loads that state and generates held-out answers. [handoff.py](part1/handoff.py) extracts the 40 generation drafts in each regular evaluation split and records the model and input digests.

The feedback experiment reads the selected weights and drafts through [prepare.py](part2/prepare.py). Within [run.py](part2/run.py), `run_stage` chooses the groups, `run_group` visits their questions, and `infer_row` handles one question. The self-check branch commits its answer before the executor produces feedback.

| Branch | Diagnosis on this draft | Submitted text |
|---|---|---|
| Self-check | `valid` | `down left left left left left` |
| Executor | `invalid \| step=6 \| reason=boundary` | `down left left left left` |

Only a complete invalid diagnosis triggers a rewrite. A bad rewrite is still submitted. That keeps the comparison fair.

## 4. What changes during search?

[Decoder.main_record](advanced/infer.py) runs each condition on a failed draft. [decode.py](advanced/decode.py) separates four decisions.

1. `constraint` chooses the rule. `Physical.blocked` masks tokens completing illegal moves. `Grammar.state` tracks the position and any partial direction word in each beam. The goal rule permits EOS only at a complete action boundary at the goal.
2. `generate_routes` asks the model for four or sixteen sequences. The ordered token IDs are the model output.
3. `beam_status` uses beam ancestry to distinguish scored tokens from padding. `evaluate_routes` reconstructs each score and executes the route. An output that reached the token limit is distinguishable from one ending in EOS.
4. `rank_and_select` orders live routes by model score. It records both the first successful rank and the submitted rank. If no candidate works, the first is submitted.

For an example where these last two decisions matter, run `python scripts/trace.py d8-test-g-0029`. The first three candidates fail in different ways. Candidate four reaches the goal.

## 5. How can we check a number?

Take the 29/40 result for plain four-beam search. Open [verify_results.py](scripts/verify_results.py) and follow `verify_search` → `routes` → `choose_route`. All 40 generated drafts enter the denominator. The 22 successful drafts are kept and seven failures are repaired. For the other eleven, no live candidate succeeds.

[Tests](tests/test_planning.py) give small, runnable examples for partial words, stopping, failed repairs, inactive beams and tie breaking. [The independent grader](supplementary/map_audit.py) walks action strings without loading a language model.
