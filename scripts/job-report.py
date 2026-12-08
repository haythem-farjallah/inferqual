"""Run the existing CLI, reserving stdout for one machine-readable report."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_git_dirty(raw):
    """Parse explicit boolean INFERQUAL_GIT_DIRTY metadata; missing/empty/invalid returns None."""
    if not isinstance(raw, str):
        return None
    norm = raw.strip().lower()
    if norm == "false":
        return False
    if norm == "true":
        return True
    return None


def apply_container_provenance(doc, env=None):
    """Bind container build commit and explicit clean/dirty status without defaulting to false."""
    env = os.environ if env is None else env
    prov = doc.get("provenance")
    if not isinstance(prov, dict):
        return doc
    commit = (env.get("INFERQUAL_GIT_COMMIT") or "").strip().lower()
    if prov.get("git_commit") is None and re.fullmatch(r"[0-9a-f]{40}", commit):
        prov["git_commit"] = commit
        prov["git_dirty"] = parse_git_dirty(env.get("INFERQUAL_GIT_DIRTY"))
    elif prov.get("git_dirty") is None and parse_git_dirty(env.get("INFERQUAL_GIT_DIRTY")) is True:
        prov["git_dirty"] = True
    return doc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        completed = subprocess.run(
            [sys.executable, "/app/benchmarks/inference.py", "--output", str(report),
             "--device", argv[0], "--execution-context", "k8s"], stdout=sys.stderr,
        )
        # Pod logs combine stdout and stderr. Only this prefixed record is collected.
        if report.is_file():
            doc = json.loads(report.read_text())
            apply_container_provenance(doc)
            print("INFERQUAL_REPORT " + json.dumps(doc, allow_nan=False))
        return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
