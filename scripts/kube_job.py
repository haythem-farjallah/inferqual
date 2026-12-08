"""Render or execute one namespace-scoped qualification Job."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

MANIFESTS = Path(__file__).resolve().parents[1] / "deploy/kubernetes"


def render(suite, image, count=None, selectors=()):
    job = json.loads((MANIFESTS / "job.json").read_text())
    profile = json.loads((MANIFESTS / "profiles.json").read_text())[suite]
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    container.update(image=image, args=[profile["device"]])
    labels = dict(profile.get("nodeSelector", {}))
    labels.update(dict(item.split("=", 1) for item in selectors))
    if labels:
        pod["nodeSelector"] = labels
    if suite == "cpu" and count is not None:
        raise ValueError("accelerator count requires a GPU or TPU Job")
    if suite != "cpu":
        count = profile["count"] if count is None else count
        if count < 1:
            raise ValueError("accelerator count must be positive")
        for resources in container["resources"].values():
            resources.update(memory=profile["memory"])
            resources[profile["resource"]] = str(count)
    return job


def extract(log, device):
    records = [line.removeprefix("INFERQUAL_REPORT ") for line in log.splitlines()
               if line.startswith("INFERQUAL_REPORT ")]
    if len(records) != 1:
        raise ValueError("expected exactly one completed benchmark report")
    report = json.loads(records[0])
    expected = {"tpu-jax", "tpu-torch-xla"} if device == "xla" else {device}
    if device == "xla" and report.get("status") == "NOT_RUN":
        expected.add("xla")
    if report["workload"]["device"] not in expected:
        raise ValueError("unexpected benchmark device")
    return report


def execute(job, namespace, out):
    out.mkdir(parents=True, exist_ok=False)

    def kubectl(*args, data=None):
        return subprocess.run(["kubectl", "--request-timeout=12s", "-n", namespace, *args],
                              input=data, text=True, stdout=subprocess.PIPE, check=True, timeout=20).stdout

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

    save("job.json", job)
    name = kubectl("create", "-f", "-", "-o", "name", data=json.dumps(job)).strip()
    try:
        deadline = time.monotonic() + job["spec"]["activeDeadlineSeconds"] + 30
        final_job = None
        while time.monotonic() < deadline:
            final_job = json.loads(kubectl("get", name, "-o", "json"))
            status = final_job.get("status", {})
            conditions = [c["type"] for c in status.get("conditions", []) if c["status"] == "True"]
            if "Failed" in conditions:
                break
            if "Complete" in conditions:
                break
            time.sleep(2)
        else:
            raise TimeoutError("qualification Job timed out")
        # Persist sanitized final batch/v1 Job state (including Complete/succeeded) for k8s_job evidence.
        save("job.json", {
            "apiVersion": final_job.get("apiVersion", "batch/v1"),
            "kind": final_job.get("kind", "Job"),
            "metadata": {"name": final_job.get("metadata", {}).get("name"), "namespace": namespace},
            "spec": job["spec"],
            "status": final_job.get("status", {}),
        })
        logs = kubectl("logs", name, "-c", "benchmark")
        container = job["spec"]["template"]["spec"]["containers"][0]
        save("candidate.json", extract(logs, container["args"][0]))
        if "Failed" in conditions:
            raise RuntimeError("qualification Job failed")
    finally:
        try:
            pods = json.loads(kubectl("get", "pods", "-l", "job-name=" + name.split("/")[-1], "-o", "json"))
            # Allowlist portable diagnostics. Node names, IPs and raw logs stay private.
            save("pods.json", [{
                "phase": p["status"].get("phase"),
                "startTime": p["status"].get("startTime"),
                "scheduled": bool(p["spec"].get("nodeName")),
                "nodeSelector": p["spec"].get("nodeSelector", {}),
                "containers": [{"imageID": c.get("imageID"), "exitCode": c.get("state", {}).get("terminated", {}).get("exitCode"),
                                "reason": c.get("state", {}).get("terminated", {}).get("reason") or c.get("state", {}).get("waiting", {}).get("reason")}
                               for c in p["status"].get("containerStatuses", [])]
            } for p in pods["items"]])
        finally:
            kubectl("delete", name, "--wait=false", "--ignore-not-found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["cpu", "gpu", "tpu"])
    parser.add_argument("--image", required=True)
    parser.add_argument("--namespace")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int)
    parser.add_argument("--selector", action="append", default=[])
    args = parser.parse_args()
    if bool(args.namespace) != bool(args.output):
        parser.error("execution requires both --namespace and --output")
    if args.suite != "cpu" and not re.fullmatch(r"[^\s@]+@sha256:[a-f0-9]{64}", args.image):
        parser.error("accelerator image must be digest pinned")
    job = render(args.suite, args.image, args.count, args.selector)
    if args.namespace:
        execute(job, args.namespace, args.output)
    else:
        print(json.dumps(job, indent=2))


if __name__ == "__main__":
    main()
