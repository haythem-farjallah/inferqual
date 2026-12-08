"""Run the existing CLI, reserving stdout for one machine-readable report."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    report = Path(tmp) / "report.json"
    completed = subprocess.run(
        [sys.executable, "/app/benchmarks/inference.py", "--output", str(report),
         "--device", sys.argv[1], "--execution-context", "k8s"], stdout=sys.stderr,
    )
    # Pod logs combine stdout and stderr. Only this prefixed record is collected.
    if report.is_file():
        doc = json.loads(report.read_text())
        prov = doc.get("provenance")
        commit = os.environ.get("INFERQUAL_GIT_COMMIT", "").strip().lower()
        if isinstance(prov, dict) and prov.get("git_commit") is None and re.fullmatch(r"[0-9a-f]{40}", commit):
            prov["git_commit"] = commit
            prov["git_dirty"] = os.environ.get("INFERQUAL_GIT_DIRTY", "false").strip().lower() == "true"
        print("INFERQUAL_REPORT " + json.dumps(doc, allow_nan=False))
    sys.exit(completed.returncode)
