"""The results ledger: every number the manuscript may quote is written here.

One entry per executed script run. An entry records what produced the numbers
(script, git commit, seed), when, and the SHA-256 of every input file read, so
a number in the paper can be traced back to the data it came from and the code
that turned it into a result.

The manuscript never reads this file directly. `analysis/make_numbers.py`
turns it into LaTeX macros, and the prose uses only those macros.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

LEDGER_PATH = os.path.join("results", "ledger.json")
ENVIRONMENT_PATH = os.path.join("results", "environment.json")


def git_commit():
    """The commit the results were produced at, with a dirty-tree marker."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"],
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def file_hash(path):
    """SHA-256 of an input file, so a changed input is visible in the ledger."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(key, script, values, inputs=(), seed=None, notes=None):
    """Writes one entry under `key`, replacing any earlier entry with that key.

    `values` is the dict of numbers that may reach the manuscript. `inputs` are
    the files that were read to produce them.
    """
    os.makedirs("results", exist_ok=True)
    ledger = {}
    if os.path.exists(LEDGER_PATH):
        with open(LEDGER_PATH) as f:
            ledger = json.load(f)

    ledger[key] = {
        "script": script,
        "git_commit": git_commit(),
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {p: file_hash(p) for p in inputs},
        "notes": notes,
        "values": values,
    }

    with open(LEDGER_PATH, "w") as f:
        json.dump(ledger, f, indent=2, sort_keys=True)
    return ledger[key]


def read(key=None):
    with open(LEDGER_PATH) as f:
        ledger = json.load(f)
    return ledger if key is None else ledger[key]


def write_environment():
    """Pins the interpreter and the libraries the results depend on."""
    os.makedirs("results", exist_ok=True)
    versions = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "rdkit", "tensorflow",
                 "joblib", "matplotlib", "vina"):
        try:
            versions[name] = getattr(__import__(name), "__version__", "unknown")
        except Exception:
            versions[name] = None

    payload = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "packages": versions,
    }
    with open(ENVIRONMENT_PATH, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return payload


if __name__ == "__main__":
    print(json.dumps(write_environment(), indent=2))
