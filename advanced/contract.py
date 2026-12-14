"""Freeze stage identity, development predictions, model choice and decision rules."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
RUN = "abc-cross-v1-diag8"
SEED = 405106
RULES = [
    "Identical frozen drafts, task prompts, symbolic first-error feedback and development-selected checkpoint.",
    "Regular dev and test each contain 40 independently sampled A/B/C 16/12/12 generation tasks, without pair selection.",
    "The 168 regular test tasks are scored separately from eight strict generation pairs and eight verification pairs.",
    "Keep successful drafts and reuse shared valid controls. No training. One decode per applicable arm.",
    "Plain4 rank one versus first successful in its identical four returned slots. If none pass, submit rank one.",
    "Four- and sixteen-beam physical checks prohibit action completions crossing a wall or boundary; retain EOS.",
    "Canonical direction grammar, with and without physical checks, and an arm permitting EOS only at the goal.",
    "Tokenizer-specific canonical spellings. No sampling, score renormalization, forced goal visit or loop ban.",
    "Same maximum of 64 new tokens; identify scored EOS, cap and inactive beams from token ancestry.",
    "Wall probes require no shared feasible solution and a common failing draft with identical first-error feedback.",
    "Wall probes draw only from the extra generation pairs. The eight extra verification pairs retain their own denominator.",
    "Keep model feedback, action scoring, physical rules and the externally supplied goal test separate in interpretation.",
]


def file_sha(path):
    p = Path(path)
    if p.is_file():
        opener = p.open
    elif Path(str(p) + ".gz").is_file():
        opener = lambda mode: gzip.open(str(p) + ".gz", mode)
    else:
        raise FileNotFoundError(p)
    digest = hashlib.sha256()
    with opener("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path, blob):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix="." + path.name, suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, path)


def digests(out):
    sources = ("contract.py", "prepare.py", "infer.py", "decode.py", "audit.py")
    results = ("dev.pools.jsonl", "dev.probes.jsonl", "dev.runtime.json", "dev.audit.json")
    return {
        **{f: file_sha(HERE / f) for f in sources},
        **{"results/" + f: file_sha(out / f) for f in results},
    }


def check_lock(out):
    out = Path(out)
    lock = json.loads((out / "lock.json").read_bytes())
    assert lock["run_id"] == RUN and lock["seed"] == SEED and lock["rules"] == RULES
    assert lock["hashes"] == digests(out), "Development artifacts or code changed after lock"
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["lock"])
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--inputs", type=Path, default=HERE / "inputs")
    a = p.parse_args()
    out = a.out.resolve()
    if (out / "lock.json").exists():
        check_lock(out)
        return
    assert not (out / "test.runtime.json").exists()
    m = json.loads((a.inputs / "dev.manifest.json").read_bytes())
    r = json.loads((out / "dev.runtime.json").read_bytes())
    assert m["run_id"] == RUN and m["seed"] == SEED and m["stage"] == "dev" and m["model"] == r["model"]
    assert r["binding"]["manifest_sha256"] == file_sha(a.inputs / "dev.manifest.json")
    assert (
        r["binding"]["inputs_sha256"]
        == file_sha(a.inputs / "dev.jsonl")
        == m["datasets"]["dev"]["inputs_sha256"]
    )
    assert (
        r["binding"]["probes_sha256"]
        == file_sha(a.inputs / "dev.probes.jsonl")
        == m["datasets"]["dev"]["probes_sha256"]
    )
    lock = dict(
        schema_version=1,
        run_id=RUN,
        seed=SEED,
        utc=datetime.now(timezone.utc).isoformat(),
        model=m["model"],
        rules=RULES,
        hashes=digests(out),
        dev_manifest_sha256=r["binding"]["manifest_sha256"],
    )
    write_atomic(out / "lock.json", (json.dumps(lock, indent=2) + "\n").encode())
    print("Locked", out / "lock.json")


if __name__ == "__main__":
    main()
