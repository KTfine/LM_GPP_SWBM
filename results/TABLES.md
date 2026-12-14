# Experimental results

Route triples in Tables 1 and 6 give reached / feasible / shortest counts. Feasible routes obey movement rules but may end away from the goal.

## Table 1. Generation and repair

| Method | Generation (40) | Single (96) | Double (96) |
| --- | --- | --- | --- |
| Direct draft | 22 / 25 / 22 | 0 / 24 / 0 | 0 / 21 / 0 |
| Self-verification + repair | 22 / 25 / 22 | 38 / 61 / 38 | 40 / 54 / 40 |
| Executor + greedy | 23 / 26 / 23 | 64 / 74 / 64 | 63 / 68 / 60 |
| Plain, top 1 | 23 / 26 / 23 | 65 / 75 / 65 | 64 / 69 / 62 |
| Plain, selected | 29 / 31 / 29 | 83 / 86 / 83 | 81 / 84 / 79 |
| Physical mask | 38 / 40 / 37 | 95 / 96 / 95 | 93 / 94 / 91 |
| Mask + grammar | 39 / 40 / 38 | 95 / 96 / 95 | 95 / 96 / 93 |
| Mask + grammar + goal EOS | 40 / 40 / 39 | 96 / 96 / 96 | 96 / 96 / 93 |

The model marked 13/18 failed drafts as valid. Of the 11 rewrites triggered by the model, 10 repeated the draft. After executor feedback, greedy repair repeated 16/18 failed drafts.

Each repair group contains 64 repair prompts and 32 invalid verification candidates. The other 32 verification controls are already valid. See Table 6 for verification scores.

## Table 2. First failure of the original candidate

| Split | Fault | Flagged | Step | Reason | Repaired |
| --- | --- | --- | --- | --- | --- |
| test | obstacle | 4/8 | 3/8 | 3/8 | 10/16 |
| test | boundary | 2/8 | 2/8 | 2/8 | 9/16 |
| test | illegal_action | 8/8 | 6/8 | 8/8 | 9/16 |
| test | wrong_goal | 5/8 | 1/8 | 2/8 | 13/16 |
| ood | obstacle | 9/14 | 0/14 | 5/14 | 10/19 |
| ood | boundary | 3/6 | 1/6 | 1/6 | 10/17 |
| ood | illegal_action | 5/5 | 4/5 | 5/5 | 11/14 |
| ood | wrong_goal | 1/7 | 0/7 | 0/7 | 11/14 |

The verification columns use only invalid candidates. The repair column uses only native repair prompts.

## Table 3. Unseen layouts

| Task / method | Regular (80) | Shortest | Stress (20) | Shortest |
| --- | --- | --- | --- | --- |
| generation / draft | 48 | 46 | 0 | 0 |
| generation / greedy | 49 | 46 | 0 | 0 |
| generation / final | 80 | 70 | 15 | 11 |
| single / final | 80 | 79 | 19 | 19 |
| double / final | 80 | 77 | 16 | 14 |
| Legal random walks | 90.0% | 3.7% | 43.4% | 0.03% |

## Table 4. Greedy / four-beam top 1 / four-beam selected

| Constraint | Generation (40) | Single (96) | Double (96) |
| --- | --- | --- | --- |
| plain | 23 / 23 / 29 | 64 / 65 / 83 | 63 / 64 / 81 |
| grammar | 23 / 23 / 29 | 64 / 65 / 83 | 63 / 64 / 82 |
| physical | 27 / 31 / 38 | 78 / 83 / 95 | 76 / 80 / 93 |
| both | 27 / 33 / 39 | 79 / 83 / 95 | 77 / 82 / 95 |
| goal_eos | 37 / 40 / 40 | 91 / 96 / 96 | 93 / 96 / 96 |
| plain, 16 selected | 36 | 93 | 92 |
| physical, 16 selected | 40 | 96 | 95 |

## Table 5. Difficulty A / B / C

| Split | Generation | Verification | Repair |
| --- | --- | --- | --- |
| train | 600 / 300 / 300 | 1120 / 240 / 240 | 840 / 180 / 180 |
| dev | 16 / 12 / 12 | 32 / 24 / 24 | 32 / 24 / 24 |
| test | 16 / 12 / 12 | 24 / 20 / 20 | 24 / 20 / 20 |

Training counts come from the sampler quotas. Development and test counts come from the saved questions.

## Table 6. Baselines at their best development epochs

| Model | Epoch | Dev | Gen (40) | F1 | Step | Reason | Repair (64) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flan-t5-small | 26 | 0.500 | 14 / 15 / 14 | 0.686 | 12/32 | 15/32 | 41 / 47 / 41 |
| flan-t5-base | 27 | 0.642 | 22 / 25 / 22 | 0.670 | 12/32 | 15/32 | 41 / 49 / 41 |
| bart-base | 29 | 0.460 | 15 / 16 / 15 | 0.619 | 7/32 | 17/32 | 39 / 45 / 39 |
| Horizontal first | - | - | 13 / 13 / 13 | - | - | - | - |
| Vertical first | - | - | 12 / 12 / 12 | - | - | - | - |

## Section 11. Sensitivity to obstacle placement

| Probe | Correct (16) | Both correct (8) |
| --- | --- | --- |
| diagnostic | 7 | 0 |
| gen_diagnostic | 9 | 3 |
| Top 1 on own board | 7 | - |
| Top 1 on other board | 1 | - |
