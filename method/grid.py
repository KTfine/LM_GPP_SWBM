"""One grid executor for data construction, feedback and scoring."""
from collections import deque

DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def execute(row, actions):
    """Walk the full route. A legal route ending elsewhere fails at step n + 1."""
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
    return dict(
        success=success,
        feasible=reason in (None, "wrong_goal"),
        step=step,
        reason=reason,
        trajectory=trajectory,
        attempted=attempted,
    )


def shortest(row):
    """All moves cost one. BFS reaches each cell at its minimum distance."""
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


def grade(world, route):
    """Report the first failure and how often the agent revisited a cell."""
    actions = route.split() if isinstance(route, str) else route
    result = execute(world, actions)
    path = result["trajectory"]
    revisits = len(path) - len(set(map(tuple, path)))
    return dict(success=result["success"], reason=result["reason"], step=result["step"],
                length=len(actions), repeats=revisits)
