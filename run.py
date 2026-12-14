"""Run one experiment from the paper. All new predictions go to output/."""
import argparse
import os
from pathlib import Path

from config import OUTPUT, ROOT, RULES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "train", "baselines", "feedback", "search",
                                          "walls", "holdout", "tables", "trace"))
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="Directory of predictions for tables or trace")
    parser.add_argument("--id", default="d8-test-g-0011", help="Question ID for trace")
    parser.add_argument("--rule", choices=RULES, default="goal_eos", help="Four-beam rule to show in trace")
    args = parser.parse_args()
    if args.stage == "data":
        from data.build import build
        return build()
    if args.stage == "tables":
        from experiments.tables import report
        return print(report(args.results))
    if args.stage == "trace":
        from experiments.trace import trace
        return trace(args.results, args.id, args.rule)

    if args.stage in ("train", "baselines"):
        from method.model import setup_device
        setup_device()
        if args.stage == "train":
            from experiments.train import train
            return train()
        from experiments.baselines import run
        return run()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from method.model import GridModel, setup_device
    from experiments import feedback, holdout, search, walls
    from experiments.baselines import selection

    setup_device(deterministic=True)
    key = selection()["primary"]
    model = GridModel(key, OUTPUT / "checkpoints" / f"{key}.pt")
    stages = {"feedback": feedback.run, "search": search.run, "walls": walls.run, "holdout": holdout.run}
    stages[args.stage](model)


if __name__ == "__main__":
    main()
