# How a grid becomes three tasks

Each grid has six rows and six columns. Coordinates are zero-based, so `down` increments the row and `left` decrements the column. Each move costs one. Breadth-first search (BFS) supplies a shortest reference route and its length.

[The PPNL source](https://github.com/MohamedAghzal/llms-as-path-planners/tree/5fd0376fc50ae9860bc986085165ebac5675fd44/ppnl-spatial-temporal-reasoning) supplies single-goal grids and a reference executor. [fetch_raw.py](fetch_raw.py) checks the source bytes against [the manifest](frozen/manifest.json). [inventory.py](inventory.py) removes duplicates, zero-step examples and unreachable goals. The official unseen layouts form the held-out pool. A seeded draw assigns about 15% of the remaining obstacle layouts to development. All tasks on a given source layout stay in the same split.

## Difficulty

- **A**. Moving horizontally then vertically or vertically then horizontally works.
- **B**. Both fixed orders fail. A different ordering can still attain the Manhattan distance.
- **C**. Every feasible solution needs extra moves to go around obstacles.

| Regular split | Generate A / B / C | Verify A / B / C | Repair A / B / C | Total |
|---|---:|---:|---:|---:|
| Train | 600 / 300 / 300 | 1120 / 240 / 240 | 840 / 180 / 180 | 4,000 |
| Development | 16 / 12 / 12 | 32 / 24 / 24 | 32 / 24 / 24 | 200 |
| Test | 16 / 12 / 12 | 24 / 20 / 20 | 24 / 20 / 20 | 168 |

## Inputs and targets

[render and complete](data_build.py) construct a text-to-text example. The prefix selects the task. This example uses the released test grid `d8-test-g-0011` to illustrate all three prompt forms.

| Prefix | Information in the prompt | Example target |
|---|---|---|
| `generate` | Map, start, goal | `down left left left left` |
| `verify` | Map and candidate with an extra left move | `invalid \| step=6 \| reason=boundary` |
| `repair` | Map, candidate and first-error feedback | `down left left left left` |

Half the verification candidates are valid, including non-shortest routes. Invalid candidates cover collisions, boundary violations, illegal words and wrong endpoints. The executor checks the actual first failure after each edit.

## Which questions count?

The 40 regular generation problems are drawn within difficulty strata independently of the paired diagnostics. A separate set of eight generation pairs uses the same endpoints on two layouts with disjoint legal first moves. Eight verification pairs move one obstacle while keeping the route fixed. These 32 questions bring the formal test inventory to 200.

The single-error and double-error comparison uses the 128 regular verification and repair maps. Each double edit starts from the same reference path as its single-edit counterpart. Both individual edits and their combination must fail. There are 96 invalid drafts per condition and 32 shared valid controls. The 96 pairs measure repair. The controls measure how often a correct route survives.

[map_audit.py](../supplementary/map_audit.py) separately constructs 100 new layouts after excluding 832 known obstacle layouts. The stress group requires at least ten moves and at least four moves beyond the Manhattan distance.
