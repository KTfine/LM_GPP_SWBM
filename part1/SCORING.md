# Scoring and model selection

## From a route to a score

[execute](grid.py) walks the entire sequence unless an action fails. It records the first failure using one-based indices. If every move is legal but the route ends in the wrong cell, the error is `wrong_goal` at the number of moves plus one. Visiting the goal halfway through a route is insufficient.

[judge](scoring.py) records four increasingly strict properties.

1. A **parseable** route contains at least one action and only the four lower-case direction words.
2. A **feasible** route also avoids obstacles and stays on the grid.
3. A **successful** route also ends at the goal.
4. An **optimal** route also has the shortest length found by BFS.

Any optimal route receives credit. All rates use the full task denominator unless a subset is explicitly named.

## Verification

A valid answer is `valid` or a complete `invalid | step=N | reason=R` diagnosis with a positive integer step and one of the four error categories. Unparseable output is an incorrect classification. Macro-F1 averages the F1 scores of the valid and invalid classes. Localization divides correct first-error steps by the number of genuinely invalid candidates.

## Selecting a checkpoint

All three architectures learn from the same 4,000 mixed examples per epoch. Each epoch uses 125 batches of 32. Cross-entropy updates the weights. The 200 development questions determine model selection.

```text
verification = (macro_f1 + localization) / 2
dev_score = (generation_success + verification + repair_success) / 3
```

[select_model.py](select_model.py) compares development score, generation success, repair success and localization in that order. Exact ties within a model keep the earlier epoch. Across models, ties favor fewer parameters and then the lexicographically earlier model name. Selection is locked before test inference.

## Selecting a repair

The self-check and executor branches each see the same draft. Only a parsed invalid diagnosis triggers one rewrite. The branch submits that rewrite even if it is worse.

[decode.py](../advanced/decode.py) scores each live beam by its mean token log probability. It keeps the model's top choice for comparison. The executor checks the candidates in ranked order, accepting the first successful route and falling back to rank one if all fail. During constrained generation, EOS at the goal is allowed. Further legal moves remain possible until EOS or the 64-token cap.

The [CPU replay](../scripts/verify_results.py) checks the released predictions, including development selection, first errors, beam ordering, first-success selection and holdout outcomes. Full runs also verify token-level scores, beam ancestry, EOS and source hashes before export.
