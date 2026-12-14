"""Expose the verified feedback records to the decoding experiment."""

from run import HERE, TAG, read, sha, write


def handoff():
    baseline = read(HERE / "baseline.json")
    results = HERE / "results"
    replay = read(results / "replay.json")
    assert replay["replayed_rows"] == 336 and replay["replayed_final_routes"] == 1008
    artifacts = {"baseline.json": {"sha256": sha(HERE / "baseline.json")}}
    for stage in ("dev", "test"):
        runtime = read(results / (stage + "_runtime.json"))
        assert runtime["selected"] == baseline["selected"]
        assert runtime["hashes"]["baseline_sha256"] == artifacts["baseline.json"]["sha256"]
        for name, digest in runtime["artifact_sha256"].items():
            path = results / name
            assert sha(path) == digest
            artifacts["results/" + name] = {"sha256": digest, "path": str(path)}
    return dict(
        run_tag=TAG,
        stage="part2_items_1_2",
        ready=True,
        status="complete",
        seed=baseline["seed"],
        selected=baseline["selected"],
        upstream={"p1_ready_sha256": baseline["p1_ready_sha256"]},
        artifacts=artifacts,
    )


if __name__ == "__main__":
    write(HERE / "handoff.json", handoff())
