"""Start one foreground P6 command on an idle GPU of this shared server."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


def idle_gpus():
    xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=10)
    idle = {}
    for gpu in ET.fromstring(xml).findall("gpu"):
        uuid = gpu.findtext("uuid", "")
        used = gpu.findtext("fb_memory_usage/used", "").split()
        processes = gpu.find("processes")
        if (
            uuid.startswith("GPU-")
            and gpu.findtext("utilization/gpu_util") == "0 %"
            and len(used) == 2
            and used[0].isdigit()
            and used[1] == "MiB"
            and int(used[0]) <= 64
            and processes is not None
            and len(processes) == 0
            and not (processes.text or "").strip()
        ):
            idle[uuid] = gpu.get("id")
    return idle


def main(command):
    if not command:
        sys.exit("Usage: scripts/run-gpu COMMAND [ARG ...]")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        sys.exit("A CUDA device mask is already set. Run from a fresh SSH session.")
    lock_dir = Path(__file__).resolve().parents[1] / ".gpu-locks"
    lock_dir.mkdir(exist_ok=True)
    candidates = idle_gpus()
    for _ in range(2):
        if not candidates:
            break
        time.sleep(2)
        current = idle_gpus()
        candidates = {gpu: pci for gpu, pci in candidates.items() if gpu in current}
    for uuid, pci in candidates.items():
        with (lock_dir / uuid).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if uuid not in idle_gpus():
                continue
            # Keep the lock across exec, including the time before CUDA initializes.
            os.set_inheritable(lock.fileno(), True)
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            print(f"P6 GPU {uuid} (PCI {pci}) -> cuda:0", file=sys.stderr, flush=True)
            os.execvp(command[0], command)
    sys.exit("No idle GPU available. P6 command did not start.")


if __name__ == "__main__":
    main(sys.argv[1:])
