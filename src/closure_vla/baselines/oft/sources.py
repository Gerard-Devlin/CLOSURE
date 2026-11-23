"""Stage and authenticate local upstream files used by the OFT adapters."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

LOCK = json.loads(Path(__file__).with_name("upstreams.lock.json").read_text())
METHOD_FILES = {
    "fastv": ("fast_llama.py",),
    "divprune": ("div_arch.py",),
    "specprune": ("spec_llama.py", "spec_constants.py", "spec_helpers.py"),
}


def verify(name, data):
    if hashlib.sha256(data).hexdigest() != LOCK[name]["sha256"]:
        raise ValueError(f"{name} differs from the pinned author source")
    return data


def verified_source(directory, name):
    return verify(name, (directory / name).read_bytes()).decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHOD_FILES)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = {}
    for name in METHOD_FILES[args.method]:
        entry = LOCK[name]
        revision_path = f"{entry['commit']}:{entry['path']}"
        payload = subprocess.check_output(["git", "-C", str(args.checkout), "show", revision_path])
        files[name] = verify(name, payload)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, payload in files.items():
        (args.output / name).write_bytes(payload)


if __name__ == "__main__":
    main()
