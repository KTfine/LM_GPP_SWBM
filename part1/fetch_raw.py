"""Fetch the five byte-pinned PPNL inputs, or verify and copy an offline cache."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MANIFEST_SHA256 = "e27cb9168fceaf5bbbb9d1dcf96ee3dd0f912584e139a3e5c055c2036e88c2be"
UPSTREAM = "https://raw.githubusercontent.com/MohamedAghzal/llms-as-path-planners"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def manifest():
    path = ROOT / "frozen" / "manifest.json"
    if sha256(path) != MANIFEST_SHA256:
        raise ValueError(f"Unexpected frozen manifest: {path}")
    return json.loads(path.read_bytes())


def fetch(raw_from=None):
    release = manifest()
    dest = ROOT / "raw"
    dest.mkdir(exist_ok=True)
    base_url = f"{UPSTREAM}/{release['revision']}/ppnl-spatial-temporal-reasoning"
    for name, expected in release["source_sha256"].items():
        path = dest / name
        if path.exists():
            if sha256(path) != expected:
                raise ValueError(f"Existing input differs from the release: {path}")
            continue
        subdir = "evaluate" if name == "executor-point-sg.py" else "data-synthesis/environments_init_goal_sg"
        source = (raw_from / name).open("rb") if raw_from else urlopen(
            Request(f"{base_url}/{subdir}/{name}", headers={"User-Agent": "LM-GPP-data-rebuild"}), timeout=120)
        with source, NamedTemporaryFile(dir=dest, delete=False) as stream:
            temp_path = Path(stream.name)
            try:
                shutil.copyfileobj(source, stream)
            except BaseException:
                stream.close()
                temp_path.unlink(missing_ok=True)
                raise
        try:
            if sha256(temp_path) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Verified {len(release['source_sha256'])} PPNL inputs in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-from", type=Path, help="Offline directory containing the five original PPNL files")
    fetch(parser.parse_args().raw_from)
