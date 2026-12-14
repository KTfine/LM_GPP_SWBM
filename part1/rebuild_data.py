"""Reconstruct the frozen release and run its independent CPU checks."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from fetch_raw import ROOT, fetch, manifest, sha256


def run(*args):
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=ROOT, check=True)


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Release hash mismatch: {path}")


def check_audit_files(release):
    # Some frozen audit writers use the platform default newline. Normalize only
    # generated JSON and only if the result is exactly the published byte stream.
    from hashlib import sha256 as hash_bytes
    for name, expected in release["acceptance_and_scoring_sha256"].items():
        path = ROOT / name
        if os.linesep != "\n" and path.suffix == ".json" and sha256(path) != expected:
            normalized = path.read_bytes().replace(b"\r\n", b"\n")
            if hash_bytes(normalized).hexdigest() == expected:
                path.write_bytes(normalized)
        verify(path, expected)


def rebuild(raw_from):
    release = manifest()
    released_manifest = ROOT / "frozen/manifest.json"
    fetch(raw_from)
    data = ROOT / "data"
    if data.exists():
        verify(data / "manifest.json", sha256(released_manifest))
        for split, expected in release["sha256"].items():
            verify(data / f"{split}.jsonl", expected)
        check_audit_files(release)
        if not (ROOT / "results/dev_summary.json").exists():
            run("score_experiment.py", "dev")
        print("Existing frozen data verified.")
        return

    run("data_build.py", "--preview", "--out", "data_preview")
    run("sample_acceptance.py", "--data", "data_preview", "--dev-double", "data_preview/ood.jsonl",
        "--dev-collision-pairs", "data_preview/diagnostic.jsonl", "--dev-generation-pairs",
        "data_preview/gen_diagnostic.jsonl", "--out", "acceptance")
    from score_experiment import baseline_split
    baseline_split(ROOT / "data_preview", ROOT / "results_preview", "dev")
    run("data_build.py", "--out", "data_staging")
    run("independent_check.py", "--data", "data_staging", "--output", "acceptance/independent_data.json")
    staging = ROOT / "data_staging"
    generated = json.loads((staging / "manifest.json").read_bytes())
    for key in ("protocol", "seed", "revision", "inventory", "totals", "rejection_counts", "sample_stats",
                "code_sha256", "source_sha256", "sha256", "strata", "predecessor_hashes", "preserved_verification_repair"):
        if generated[key] != release[key]:
            raise ValueError(f"Construction differs in manifest field {key}")
    for split in ("train", "dev"):
        verify(ROOT / "data_preview" / f"{split}.jsonl", release["sha256"][split])
    check_audit_files(release)
    with TemporaryDirectory(dir=ROOT) as temp_dir:
        ready = Path(temp_dir) / "data"
        ready.mkdir()
        for split, expected in release["sha256"].items():
            source = staging / f"{split}.jsonl"
            verify(source, expected)
            shutil.copyfile(source, ready / source.name)
        # Preserve the published freeze date. data_staging/manifest.json retains
        # the elapsed time of this local reconstruction.
        shutil.copyfile(released_manifest, ready / "manifest.json")
        ready.rename(data)
    run("score_experiment.py", "dev")
    print("Reproduced the six frozen datasets and their recorded audit evidence.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-from", type=Path, help="Use original PPNL inputs from an offline directory")
    rebuild(parser.parse_args().raw_from)
