"""Transport same-attempt suite evidence into the Go release CLI's input format."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

MAX_BYTES = 32 * 1024 * 1024
# Fixed archive members prevent path traversal and require raw evidence for PASS.
FILES = {
    "unit": {"go-test.json", "tests.log"},
    "cpu": {"baseline.json", "candidate.json", "compare.json"},
    "gpu": {"baseline.json", "job/candidate.json", "job/pods.json", "job/job.json", "compare.json"},
    "tpu": {"baseline.json", "job/candidate.json", "job/pods.json", "job/job.json", "compare.json"},
    "kubernetes": {"job/candidate.json", "job/pods.json", "job/job.json", "validation.json"},
    "numa": set(),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def context(suite):
    env = os.environ
    return dict(suite=suite, repository=env["GITHUB_REPOSITORY"], candidate=env["GITHUB_SHA"],
                ref=env["GITHUB_REF"], workflow=env["GITHUB_WORKFLOW_REF"],
                workflow_sha=env["GITHUB_WORKFLOW_SHA"], event=env["GITHUB_EVENT_NAME"],
                run_id=env["GITHUB_RUN_ID"], attempt=env["GITHUB_RUN_ATTEMPT"],
                environment="qualification-" + suite, plan_sha256=env["PLAN_DIGEST"])


def strict_loads(raw):
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity literals."""
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")

    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key: {key}")
            obj[key] = value
        return obj

    def no_nonfinite(token):
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(raw, object_pairs_hook=no_dupes, parse_constant=no_nonfinite)


VALID_STATUSES = {"PASS", "FAIL", "NOT_RUN", "UNAVAILABLE", "ERROR"}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pack(root, suite, status, reason=None):
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid suite status: {status}")
    files = {name: digest((root / name).read_bytes()) for name in FILES[suite]
             if (root / name).is_file()}
    if status == "PASS" and (not files or set(files) != FILES[suite]):
        raise ValueError("successful suite lacks its required output files")
    manifest = {"context": context(suite), "status": status, "files": files}
    if status != "PASS" and reason:
        manifest["reason"] = str(reason).strip()
    write(root / "manifest.json", manifest)


def unpack(blob, archive_digest, suite, destination):
    if len(blob) > MAX_BYTES or "sha256:" + digest(blob) != archive_digest:
        raise ValueError("artifact size or archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = [i for i in archive.infolist() if not i.is_dir()]
        if any(((i.external_attr >> 16) & 0o170000) == 0o120000 for i in members):
            raise ValueError("symlink members are not allowed in suite artifacts")
        names = {i.filename for i in members}
        if (len(names) != len(members) or names - (FILES[suite] | {"manifest.json"})
                or sum(i.file_size for i in members) > MAX_BYTES):
            raise ValueError("unexpected artifact members or size")
        manifest = strict_loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or manifest.get("context") != context(suite):
            raise ValueError("stale or mismatched artifact provenance")
        status = manifest.get("status")
        if status not in VALID_STATUSES:
            raise ValueError("invalid suite status in manifest")
        hashes = manifest["files"]
        if not isinstance(hashes, dict) or set(hashes) != names - {"manifest.json"}:
            raise ValueError("artifact inventory mismatch")
        if status == "PASS" and (not hashes or set(hashes) != FILES[suite]):
            raise ValueError("incomplete successful suite artifact")
        verified = {}
        for name, expected in hashes.items():
            data = archive.read(name)
            if not data or digest(data) != expected:
                raise ValueError("missing content or invalid digest: " + name)
            verified[name] = data
        if status == "PASS" and suite in ("cpu", "gpu", "tpu", "kubernetes"):
            cand_name = "candidate.json" if suite == "cpu" else "job/candidate.json"
            cand_doc = strict_loads(verified[cand_name])
            prov = cand_doc.get("provenance") or {}
            rev = prov.get("git_commit")
            if rev != os.environ["GITHUB_SHA"]:
                raise ValueError("candidate report provenance.git_commit does not match GITHUB_SHA")
            if prov.get("git_dirty") is not False:
                raise ValueError("candidate report provenance.git_dirty must be false")
            if suite in ("cpu", "gpu", "tpu"):
                base_doc = strict_loads(verified["baseline.json"])
                base_prov = base_doc.get("provenance") or {}
                base_rev = base_prov.get("git_commit")
                if not isinstance(base_rev, str) or len(base_rev) != 40 or base_rev == os.environ["GITHUB_SHA"]:
                    raise ValueError("baseline report must record a distinct 40-hex provenance.git_commit")
                if base_prov.get("git_dirty") is not False:
                    raise ValueError("baseline report provenance.git_dirty must be false")
        for name, data in verified.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        destination.mkdir(parents=True, exist_ok=True)
        write(destination / "manifest.json", manifest)
    artifacts = []
    for name, value in sorted(hashes.items()):
        kind = "log"
        if name.endswith("candidate.json"):
            kind = "benchmark_report"
        elif name == "baseline.json":
            kind = "baseline_report"
        elif name == "compare.json":
            kind = "gate_diagnostic"
        elif name == "go-test.json":
            kind = "go_test_json"
        elif suite == "kubernetes" and name == "job/job.json":
            kind = "k8s_job"
        artifacts.append({"kind": kind, "path": f"{suite}/{name}", "sha256": value})
    record = {"suite": suite, "status": status, "artifacts": artifacts}
    if record["status"] != "PASS":
        default_reason = ("no trusted NUMA producer configured" if suite == "numa"
                          else "suite did not complete successfully; see producer logs")
        record["reason"] = str(manifest.get("reason") or default_reason).strip() or default_reason
    return record


def api(endpoint):
    return subprocess.check_output(["gh", "api", endpoint], timeout=60)


def collect(plan_path, root):
    env = os.environ
    plan = strict_loads(plan_path.read_bytes())
    if plan["plan_sha256"] != env["PLAN_DIGEST"] or plan["candidate_sha"] != env["GITHUB_SHA"]:
        raise ValueError("regenerated release plan differs from producer plan")
    repo = env["GITHUB_REPOSITORY"]
    run_id, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    prefix = f"repos/{repo}/actions/runs/{run_id}"
    run = json.loads(api(f"{prefix}/attempts/{attempt}"))
    branch = env["DEFAULT_BRANCH"]
    workflow = ".github/workflows/accelerator.yml"
    if (run["repository"]["full_name"] != repo or run["head_repository"]["full_name"] != repo
            or str(run["id"]) != run_id or str(run["run_attempt"]) != attempt
            or run["head_sha"] != env["GITHUB_SHA"] or run["head_branch"] != branch
            or run["event"] != "workflow_dispatch" or run["path"] != workflow
            or env["GITHUB_REF"] != "refs/heads/" + branch or env["GITHUB_REF_PROTECTED"] != "true"
            or env["GITHUB_WORKFLOW_REF"] != f"{repo}/{workflow}@refs/heads/{branch}"
            or env["GITHUB_WORKFLOW_SHA"] != env["GITHUB_SHA"]):
        raise ValueError("unexpected GitHub execution context")
    jobs = json.loads(api(f"{prefix}/attempts/{attempt}/jobs?per_page=100"))["jobs"]
    records = []
    for suite in plan["required"]:
        if suite not in FILES:
            continue  # Go diagnoses missing evidence for new suites.
        name = f"suite-{suite}-{run_id}-{attempt}"
        try:
            listing = json.loads(api(f"{prefix}/artifacts?name={name}"))
            if listing["total_count"] == 0:
                continue
            item, = listing["artifacts"]
            if (listing["total_count"] != 1 or item["name"] != name or item["expired"]
                    or not 0 < item["size_in_bytes"] <= MAX_BYTES):
                raise ValueError("ambiguous, expired or oversized artifact")
            blob = api(f"repos/{repo}/actions/artifacts/{int(item['id'])}/zip")
            record = unpack(blob, item["digest"], suite, root / suite)
            job, = [job for job in jobs if job["name"] == "Produce " + suite]
            if job["status"] != "completed" or (record["status"] == "PASS" and job["conclusion"] != "success"):
                raise ValueError("suite artifact conflicts with GitHub job outcome")
            write(root / suite / "receipt.json", {"artifact_id": item["id"], "digest": item["digest"],
                                                   "job_id": job["id"], "conclusion": job["conclusion"]})
        except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
            record = {"suite": suite, "status": "ERROR", "reason": str(exc)}
        records.append(record)
    write(root / "evidence.json", {"schema_version": 1, "suites": records,
                                   "base_sha": plan["base_sha"], "candidate_sha": plan["candidate_sha"],
                                   "plan_sha256": plan["plan_sha256"]})


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    elif sys.argv[1] == "collect":
        collect(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("expected pack or collect")
