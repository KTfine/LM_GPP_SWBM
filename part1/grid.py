"""PPNL coordinates, exact official reachability, and strict first-error feedback."""

import ast
from collections import deque
from pathlib import Path

DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
RAW = Path(__file__).resolve().parent / "raw"
source = ast.parse((RAW / "executor-point-sg.py").read_bytes())
function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "is_goal")
scope = {}
exec(compile(ast.Module([function], type_ignores=[]), "executor-point-sg.py", "exec"), scope)
is_goal = scope["is_goal"]


def official(row, actions):
    grid = [[0] * 6 for _ in range(6)]
    for r, c in row["obstacles"]:
        grid[r][c] = 1
    r, c = row["goal"]
    grid[r][c] = 3
    return is_goal(grid, tuple(row["start"]), " ".join(actions), 6, 6)


def execute(row, actions):
    obstacles = set(map(tuple, row["obstacles"]))
    pos = tuple(row["start"])
    trajectory = [list(pos)]
    step = reason = attempted = None
    for i, action in enumerate(actions, 1):
        if action not in DELTAS:
            step, reason = i, "illegal_action"
            break
        dr, dc = DELTAS[action]
        dest = pos[0] + dr, pos[1] + dc
        if not all(0 <= v < 6 for v in dest):
            step, reason, attempted = i, "boundary", list(dest)
            break
        if dest in obstacles:
            step, reason, attempted = i, "obstacle", list(dest)
            break
        trajectory.append(list(dest))
        pos = dest
    if reason is None and pos != tuple(row["goal"]):
        step, reason = len(actions) + 1, "wrong_goal"
    success = reason is None
    if all(a in DELTAS for a in actions):
        expected = 1 if success else 2 if reason == "obstacle" else 0
        assert official(row, actions) == expected
    return dict(
        success=success,
        feasible=reason in (None, "wrong_goal"),
        step=step,
        reason=reason,
        trajectory=trajectory,
        attempted=attempted,
    )


def shortest(row):
    start = tuple(row["start"])
    goal = tuple(row["goal"])
    blocked = set(map(tuple, row["obstacles"]))
    frontier = deque([(start, [])])
    seen = {start}
    while frontier:
        pos, path = frontier.popleft()
        if pos == goal:
            return path
        for action, (dr, dc) in DELTAS.items():
            dest = pos[0] + dr, pos[1] + dc
            if dest not in blocked and dest not in seen and all(0 <= v < 6 for v in dest):
                frontier.append((dest, path + [action]))
                seen.add(dest)
    return None


def fixed(row, horizontal_first=True):
    dr = row["goal"][0] - row["start"][0]
    dc = row["goal"][1] - row["start"][1]
    horizontal = ["right" if dc > 0 else "left"] * abs(dc)
    vertical = ["down" if dr > 0 else "up"] * abs(dr)
    return horizontal + vertical if horizontal_first else vertical + horizontal
