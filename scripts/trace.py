"""Follow one released question from its initial route to its submitted repair."""
import argparse
from pathlib import Path

from verify_results import ARMS, ROOT, choose_route, grade, lines, shortest


def show_grid(world):
    walls = set(map(tuple, world["obstacles"]))
    print("   0 1 2 3 4 5")
    for row in range(6):
        cells = []
        for col in range(6):
            cell = (row, col)
            symbol = "#" if cell in walls else "."
            if cell == tuple(world["start"]):
                symbol = "S"
            if cell == tuple(world["goal"]):
                symbol = "G"
            cells.append(symbol)
        print(row, " ".join(cells), sep="  ")


def show_route(title, world, route):
    outcome = grade(world, route)
    if outcome["success"]:
        status = f"arrived in {outcome['length']} moves"
    else:
        status = f"{outcome['reason']} at step {outcome['step']}"
    print(f"{title:<16} {route or '(empty)'}  [{status}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", nargs="?", default="d8-test-g-0029")
    parser.add_argument("--arm", choices=sorted(ARMS), default="plain4")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    feedback = {r["id"]: r for r in lines(args.results / "feedback.jsonl")}
    if args.id not in feedback:
        parser.error("Choose an ID from results/feedback.jsonl")
    item = feedback[args.id]
    search = next(r for r in lines(args.results / "search.jsonl.gz") if r["id"] == args.id)
    world = item["world"]
    print(args.id, item["group"], args.arm)
    show_grid(world)
    print("BFS distance", len(shortest(world)))
    show_route("Initial", world, item["draft"])
    print("Self diagnosis  ", item["model_feedback"])
    show_route("Self final", world, item["self_final"])
    print("Executor        ", item["feedback"])
    show_route("Greedy repair", world, item["greedy"])
    if not search["beams"]:
        print("Initial route succeeded. No repair call was needed.")
        return
    print("\nRepair prompt")
    print(search["prompt"], "\n")
    result = search["beams"][args.arm]
    _, selected = choose_route(world, result)
    for candidate in result["pool"]:
        show_route("Rank " + str(candidate["rank"]), world, candidate["text"])
    show_route("Submitted", world, selected)


if __name__ == "__main__":
    main()
