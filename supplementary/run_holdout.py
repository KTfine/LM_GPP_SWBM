"""Run the frozen release on questions.jsonl. Start with the project GPU launcher."""

import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ADV = HERE.parent / "advanced"
QUESTIONS_HASH = "706e2cebcb7b4e2dc91d4cb7eaeb2596b2d06e2f76c625f6304b780f8a08d426"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(ADV))
from decode import action_encodings, decode, physical_pieces
from infer import bind_model, configure_device, sha


def main():
    payload = (HERE / "questions.jsonl").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == QUESTIONS_HASH
    questions = [json.loads(line) for line in payload.splitlines()]
    manifest = json.loads((ADV / "inputs/test.manifest.json").read_bytes())
    release = json.loads((ADV / "results/test.runtime.json").read_bytes())
    archive, model = Path(manifest["archive"]), manifest["model"]
    assert sha(archive / model["checkpoint"]) == model["checkpoint_sha256"]
    assert model == release["model"]
    for name, h in release["binding"]["code"].items():
        assert sha(ADV / name) == h
    for name in ("model_run.py", "data_build.py", "grid.py"):
        assert sha(archive / name) == manifest["hashes"][name]
    configure_device(manifest["seed"])
    exp, _, execute, feedback, render = bind_model(archive, model)
    enc, pieces = action_encodings(exp.tokenizer), physical_pieces(exp.tokenizer)

    def greedy(prompt):
        ids, _ = exp.encode([{"input": prompt}])
        return exp.decode(ids)[0]

    def repair(world, draft):
        event = execute(world, draft.split())
        result = dict(draft=draft, feedback=feedback(event))
        if event["success"]:
            return dict(result, greedy=draft, final=draft, rank=None)
        prompt = render(dict(world, task="repair", candidate=draft.split(), execution=event))
        ranked = decode(exp, prompt, world, "goal_eos4", enc, pieces, release["decode"], execute)
        pool = [
            dict(text=c["text"], alive=c["alive"], termination=c["termination"], rank=c["rank"])
            for c in ranked["pool"]
        ]
        rank = ranked["selected"]
        return dict(result, greedy=greedy(prompt), pool=pool, final=pool[rank - 1]["text"], rank=rank)

    output = HERE / "predictions.jsonl"
    if output.exists():
        raise FileExistsError(f"Holdout predictions already exist: {output}")
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as stream:
        for index, q in enumerate(questions, 1):
            world = q["world"]
            direct = greedy(render(dict(world, task="generate")))
            results = {
                k: repair(world, draft)
                for k, draft in (("generation", direct), ("single", q["single"]), ("double", q["double"]))
            }
            stream.write(json.dumps(dict(id=q["id"], **results)) + "\n")
            if index % 10 == 0:
                stream.flush()
                print(f"{index}/{len(questions)}", flush=True)
    tmp.replace(output)
    print(sha(output), model["checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    main()
