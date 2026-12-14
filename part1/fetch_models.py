"""Fetch immutable upstream model snapshots and verify weight file digests on CPU."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
REPOS = {"small": "google/flan-t5-small", "base": "google/flan-t5-base",
         "bart": "facebook/bart-base"}
REVISIONS = {"small": "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab",
             "base": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
             "bart": "aadd2ab0ae0c8268c7c9693540e9904811f36177"}


def fetch(key):
    repo = REPOS[key]
    if (BASE / "weights").is_symlink():
        raise ValueError("Shared snapshot directory is read-only. Run preflight.py sources to verify it.")
    out = BASE / "weights" / key
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "source.json"
    revision = REVISIONS[key]
    api = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                       params={"blobs": "true"}, timeout=40)
    api.raise_for_status()
    meta = api.json()
    rev = meta["sha"]
    assert rev == revision
    siblings = {r["rfilename"]: r for r in meta["siblings"]}
    files = {"config.json", "tokenizer.json", "spiece.model", "tokenizer_config.json",
             "generation_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"}
    files.add("model.safetensors" if "model.safetensors" in siblings else "pytorch_model.bin")
    evidence = {"repo": repo, "revision": rev, "files": {}}
    for name in sorted(files & siblings.keys()):
        entry = siblings[name]
        path = out / name
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".part")
            for site in ("huggingface.co", "hf-mirror.com"):
                url = f"https://{site}/{repo}/resolve/{rev}/{name}?download=true"
                rc = subprocess.call(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "15",
                                      "--max-time", "600", "-o", str(temp), url])
                if rc == 0 and temp.stat().st_size == entry["size"]:
                    temp.replace(path)
                    break
            if not path.exists():
                raise RuntimeError(f"Unable to fetch {repo}/{name}")
        sha = hashlib.sha256()
        git = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(8 << 20), b""):
                sha.update(chunk)
                git.update(chunk)
        assert path.stat().st_size == entry["size"]
        if entry.get("lfs"):
            assert sha.hexdigest() == entry["lfs"]["sha256"]
        else:
            assert git.hexdigest() == entry["blobId"]
        evidence["files"][name] = {"sha256": sha.hexdigest(), "bytes": entry["size"]}
        print(key, rev, name, entry["size"], flush=True)
    manifest.write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=REPOS)
    fetch(p.parse_args().key)
