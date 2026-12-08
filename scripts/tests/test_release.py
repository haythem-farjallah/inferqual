"""Exercise the producer/collector boundary and the real Go release CLI with test fixtures."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import release_evidence as evidence


class ReleaseIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.cli = Path(cls.tmp.name) / "inferqual"
        subprocess.run(["go", "build", "-o", cls.cli, "./cmd/inferqual"], check=True)
        cls.plan = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", "a" * 40, "-head", "b" * 40],
            input=b"README.md\0")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = "example/inferqual"
        self.workflow = ".github/workflows/accelerator.yml"
        env = dict(GITHUB_REPOSITORY=self.repo, DEFAULT_BRANCH="main", GITHUB_EVENT_NAME="workflow_dispatch",
                   GITHUB_SHA="b" * 40, GITHUB_REF="refs/heads/main", GITHUB_REF_PROTECTED="true",
                   GITHUB_WORKFLOW_SHA="b" * 40, GITHUB_WORKFLOW_REF=f"{self.repo}/{self.workflow}@refs/heads/main",
                   GITHUB_RUN_ID="37", GITHUB_RUN_ATTEMPT="2", PLAN_DIGEST=json.loads(self.plan)["plan_sha256"])
        self.enterContext(patch.dict(os.environ, env))
        self.plan_path = self.root / "plan.json"
        self.plan_path.write_bytes(self.plan)
        self.run = dict(repository={"full_name": self.repo}, head_repository={"full_name": self.repo},
                        id=37, run_attempt=2, head_sha="b" * 40, head_branch="main",
                        event="workflow_dispatch", path=self.workflow)
        self.job = dict(name="Produce unit", id=9, status="completed", conclusion="success")
        self.present = True
        self.producer = self.root / "producer"
        self.producer.mkdir()
        (self.producer / "tests.log").write_text("unit test fixture output\n")
        (self.producer / "go-test.json").write_text(
            '{"Action":"start","Package":"example/pkg"}\n'
            '{"Action":"pass","Package":"example/pkg","Test":"TestOK"}\n'
            '{"Action":"pass","Package":"example/pkg"}\n'
        )
        evidence.pack(self.producer, "unit", "PASS")
        self.archive()

    def archive(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for path in self.producer.iterdir():
                z.write(path, path.name)
        self.blob = buffer.getvalue()
        self.sha = "sha256:" + evidence.digest(self.blob)

    def api(self, path):
        if path.endswith("/attempts/2"):
            data = self.run
        elif path.endswith("/jobs?per_page=100"):
            data = {"jobs": [self.job]}
        elif path.endswith("/artifacts?name=suite-unit-37-2"):
            items = [dict(id=7, name="suite-unit-37-2", expired=False, digest=self.sha,
                          size_in_bytes=len(self.blob))] if self.present else []
            data = {"total_count": len(items), "artifacts": items}
        elif path.endswith("/artifacts/7/zip"):
            return self.blob
        else:
            self.fail(path)
        return json.dumps(data).encode()

    def decide(self):
        with patch.object(evidence, "api", self.api):
            evidence.collect(self.plan_path, self.root)
        return subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                               self.root / "evidence.json", "-report", self.root / "decision.json"],
                              capture_output=True).returncode

    def test_verified_same_attempt(self):
        self.assertEqual(self.decide(), 0)
        self.assertEqual(json.loads((self.root / "decision.json").read_bytes())["verdict"], "QUALIFIED")

    def test_missing(self):
        self.present = False
        self.assertEqual(self.decide(), 2)

    def test_wrong_archive_digest(self):
        self.sha = "sha256:" + "0" * 64
        self.assertEqual(self.decide(), 2)

    def test_wrong_member_digest(self):
        (self.producer / "tests.log").write_text("changed")
        self.archive()
        self.assertEqual(self.decide(), 2)

    def test_stale_bindings(self):
        for key in ("candidate", "plan_sha256", "workflow", "run_id", "attempt", "environment"):
            with self.subTest(key=key):
                evidence.pack(self.producer, "unit", "PASS")
                path = self.producer / "manifest.json"
                manifest = json.loads(path.read_bytes())
                manifest["context"][key] = "other"
                evidence.write(path, manifest)
                self.archive()
                self.assertEqual(self.decide(), 2)

    def test_unsuccessful_job(self):
        self.job["conclusion"] = "failure"
        self.assertEqual(self.decide(), 2)

    def test_reject_pr_source(self):
        self.run["event"] = "pull_request"
        with self.assertRaisesRegex(ValueError, "execution context"):
            self.decide()

    def test_unavailable_and_failed(self):
        for status, expected in [("UNAVAILABLE", 2), ("NOT_RUN", 2), ("FAIL", 1)]:
            with self.subTest(status=status):
                evidence.pack(self.producer, "unit", status)
                self.archive()
                self.assertEqual(self.decide(), expected)

    def _make_clean_cpu_pair(self):
        candidate = self.producer / "candidate.json"
        subprocess.run([sys.executable, "-m", "benchmarks.inference", "--output", candidate,
                        "--iterations", "4", "--warmup", "1"], capture_output=True, check=True)
        cand_doc = json.loads(candidate.read_bytes())
        head = cand_doc["provenance"].get("git_commit") or "b" * 40
        cand_doc["provenance"]["git_commit"] = head
        cand_doc["provenance"]["git_dirty"] = False
        evidence.write(candidate, cand_doc)

        base_doc = json.loads(candidate.read_bytes())
        base_sha = "a" * 40 if head != "a" * 40 else "c" * 40
        base_doc["provenance"]["git_commit"] = base_sha
        base_doc["provenance"]["git_dirty"] = False
        baseline = self.producer / "baseline.json"
        evidence.write(baseline, base_doc)
        return baseline, candidate, base_sha, head

    def test_go_accepts_bound_raw_cpu_artifacts_but_blocks_other_missing_suites(self):
        # Distinct baseline and candidate revisions exercise transport and the Go release CLI.
        baseline, candidate, base_sha, head = self._make_clean_cpu_pair()
        plan_bytes = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", base_sha, "-head", head],
            input=b"benchmarks/inference.py\0")
        plan = json.loads(plan_bytes)
        self.plan_path.write_bytes(plan_bytes)
        subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                        "-require-correctness", "-report", self.producer / "compare.json"],
                       capture_output=True, check=True)
        (self.producer / "tests.log").unlink()
        (self.producer / "go-test.json").unlink()
        with patch.dict(os.environ, GITHUB_SHA=head, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(self.producer, "cpu", "PASS")
            self.archive()
            record = evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")
        doc = {k: plan[k] for k in ("schema_version", "base_sha", "candidate_sha", "plan_sha256")}
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        release = [self.cli, "release", "-plan", self.plan_path, "-evidence",
                   self.root / "evidence.json", "-artifact-root", self.root,
                   "-report", self.root / "decision.json"]
        # Without the release owner's trusted baseline configuration, cpu cannot be accepted.
        self.assertEqual(subprocess.run(release, capture_output=True).returncode, 2)
        suites = json.loads((self.root / "decision.json").read_bytes())["suites"]
        self.assertFalse(next(s for s in suites if s["suite"] == "cpu")["accepted"])
        trusted = self.root / "trusted-baselines.json"
        evidence.write(trusted, {"schema_version": 1, "baselines": {"cpu": [
            a["sha256"] for a in record["artifacts"] if a["kind"] == "baseline_report"]}})
        result = subprocess.run(release + ["-trusted-baselines", trusted], capture_output=True)
        self.assertEqual(result.returncode, 2)
        suites = json.loads((self.root / "decision.json").read_bytes())["suites"]
        self.assertTrue(next(s for s in suites if s["suite"] == "cpu")["accepted"])

    def test_rejects_duplicate_json_keys_in_manifest(self):
        raw = (self.producer / "manifest.json").read_text()
        dup = raw[:-2] + ',\n  "status": "FAIL"\n}\n'
        (self.producer / "manifest.json").write_text(dup)
        self.archive()
        self.assertEqual(self.decide(), 2)

    def test_rejects_mismatched_candidate_git_commit_binding(self):
        baseline, candidate, _, _ = self._make_clean_cpu_pair()
        report = json.loads(candidate.read_bytes())
        report["provenance"]["git_commit"] = "c" * 40
        evidence.write(candidate, report)
        subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                        "-require-correctness", "-report", self.producer / "compare.json"],
                       capture_output=True, check=True)
        (self.producer / "tests.log").unlink()
        (self.producer / "go-test.json").unlink()
        with patch.dict(os.environ, GITHUB_SHA="b" * 40):
            evidence.pack(self.producer, "cpu", "PASS")
            self.archive()
            with self.assertRaisesRegex(ValueError, "git_commit"):
                evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")

    def test_rejects_self_compared_baseline_same_revision(self):
        baseline, candidate, _, head = self._make_clean_cpu_pair()
        baseline.write_bytes(candidate.read_bytes())
        subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                        "-require-correctness", "-report", self.producer / "compare.json"],
                       capture_output=True, check=True)
        (self.producer / "tests.log").unlink()
        (self.producer / "go-test.json").unlink()
        with patch.dict(os.environ, GITHUB_SHA=head):
            evidence.pack(self.producer, "cpu", "PASS")
            self.archive()
            with self.assertRaisesRegex(ValueError, "distinct 40-hex"):
                evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")

    def test_rejects_non_false_git_dirty_in_candidate_or_baseline(self):
        for target_role in ("candidate", "baseline"):
            for bad_dirty in (True, None, "MISSING"):
                with self.subTest(role=target_role, git_dirty=bad_dirty):
                    baseline, candidate, _, head = self._make_clean_cpu_pair()
                    target_path = candidate if target_role == "candidate" else baseline
                    doc = json.loads(target_path.read_bytes())
                    if bad_dirty == "MISSING":
                        doc["provenance"].pop("git_dirty", None)
                    else:
                        doc["provenance"]["git_dirty"] = bad_dirty
                    evidence.write(target_path, doc)
                    subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                                    "-require-correctness", "-report", self.producer / "compare.json"],
                                   capture_output=True, check=True)
                    for extra in ("tests.log", "go-test.json"):
                        p = self.producer / extra
                        if p.exists():
                            p.unlink()
                    with patch.dict(os.environ, GITHUB_SHA=head):
                        evidence.pack(self.producer, "cpu", "PASS")
                        self.archive()
                        with self.assertRaisesRegex(ValueError, "git_dirty must be false"):
                            evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")

    def test_go_rejects_compare_without_require_correctness_and_tampered_artifact(self):
        baseline, candidate, base_sha, head = self._make_clean_cpu_pair()
        plan_bytes = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", base_sha, "-head", head],
            input=b"benchmarks/inference.py\0")
        plan = json.loads(plan_bytes)
        self.plan_path.write_bytes(plan_bytes)
        # Legacy compare WITHOUT -require-correctness must NOT be accepted for release qualification
        subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                        "-report", self.producer / "compare.json"],
                       capture_output=True, check=True)
        (self.producer / "tests.log").unlink()
        (self.producer / "go-test.json").unlink()
        with patch.dict(os.environ, GITHUB_SHA=head, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(self.producer, "cpu", "PASS")
            self.archive()
            record = evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")
        doc = {k: plan[k] for k in ("schema_version", "base_sha", "candidate_sha", "plan_sha256")}
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        res = subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                              self.root / "evidence.json", "-artifact-root", self.root,
                              "-report", self.root / "decision.json"], capture_output=True)
        self.assertEqual(res.returncode, 2)
        cpu_outcome = next(s for s in json.loads((self.root / "decision.json").read_bytes())["suites"] if s["suite"] == "cpu")
        self.assertFalse(cpu_outcome["accepted"])

        # Re-run with -require-correctness, then tamper with unpacked candidate.json -> hash mismatch
        subprocess.run([self.cli, "-baseline", baseline, "-candidate", candidate,
                        "-require-correctness", "-report", self.producer / "compare.json"],
                       capture_output=True, check=True)
        with patch.dict(os.environ, GITHUB_SHA=head, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(self.producer, "cpu", "PASS")
            self.archive()
            record = evidence.unpack(self.blob, self.sha, "cpu", self.root / "cpu")
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        (self.root / "cpu/candidate.json").write_text((self.root / "cpu/candidate.json").read_text() + " ")
        res2 = subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                               self.root / "evidence.json", "-artifact-root", self.root,
                               "-report", self.root / "decision-tampered.json"], capture_output=True)
        self.assertEqual(res2.returncode, 2)
        cpu_tampered = next(s for s in json.loads((self.root / "decision-tampered.json").read_bytes())["suites"] if s["suite"] == "cpu")
        self.assertFalse(cpu_tampered["accepted"])
        self.assertTrue(any("sha256 mismatch" in p for p in cpu_tampered.get("problems", [])))

    def test_go_accepts_kubernetes_suite_with_final_k8s_job_and_bound_report(self):
        _, candidate, base_sha, head = self._make_clean_cpu_pair()
        plan_bytes = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", base_sha, "-head", head],
            input=b"benchmarks/inference.py\0")
        plan = json.loads(plan_bytes)
        self.plan_path.write_bytes(plan_bytes)
        k8s_prod = self.root / "k8s-prod"
        (k8s_prod / "job").mkdir(parents=True)
        (k8s_prod / "job/candidate.json").write_bytes(candidate.read_bytes())
        evidence.write(k8s_prod / "job/pods.json", [{"phase": "Succeeded"}])
        evidence.write(k8s_prod / "job/job.json", {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": "inferqual-1", "namespace": "ns"},
            "status": {"succeeded": 1, "failed": 0, "conditions": [{"type": "Complete", "status": "True"}]},
        })
        evidence.write(k8s_prod / "validation.json", {"passed": True})
        with patch.dict(os.environ, GITHUB_SHA=head, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(k8s_prod, "kubernetes", "PASS")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for p in k8s_prod.rglob("*"):
                    if p.is_file():
                        z.write(p, p.relative_to(k8s_prod).as_posix())
            blob = buf.getvalue()
            record = evidence.unpack(blob, "sha256:" + evidence.digest(blob), "kubernetes", self.root / "kubernetes")
        doc = {k: plan[k] for k in ("schema_version", "base_sha", "candidate_sha", "plan_sha256")}
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        res = subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                              self.root / "evidence.json", "-artifact-root", self.root,
                              "-report", self.root / "decision-k8s.json"], capture_output=True)
        self.assertEqual(res.returncode, 2)  # other suites still missing
        k8s_outcome = next(s for s in json.loads((self.root / "decision-k8s.json").read_bytes())["suites"] if s["suite"] == "kubernetes")
        self.assertTrue(k8s_outcome["accepted"], msg=k8s_outcome)

    def test_go_accepts_gpu_suite_with_job_json_as_log_not_k8s_job(self):
        baseline, candidate, base_sha, head = self._make_clean_cpu_pair()
        for p in (baseline, candidate):
            d = json.loads(p.read_bytes())
            d["workload"]["device"] = "cuda"
            d["workload"]["hardware"] = "Test GPU"
            evidence.write(p, d)
        plan_bytes = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", base_sha, "-head", head],
            input=b"benchmarks/gpu/cuda_runner.py\0")
        plan = json.loads(plan_bytes)
        self.plan_path.write_bytes(plan_bytes)
        gpu_prod = self.root / "gpu-prod"
        (gpu_prod / "job").mkdir(parents=True)
        (gpu_prod / "baseline.json").write_bytes(baseline.read_bytes())
        (gpu_prod / "job/candidate.json").write_bytes(candidate.read_bytes())
        evidence.write(gpu_prod / "job/pods.json", [{"phase": "Succeeded"}])
        evidence.write(gpu_prod / "job/job.json", {
            "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "inferqual-gpu"},
            "status": {"succeeded": 1, "failed": 0, "conditions": [{"type": "Complete", "status": "True"}]},
        })
        subprocess.run([self.cli, "-baseline", gpu_prod / "baseline.json",
                        "-candidate", gpu_prod / "job/candidate.json",
                        "-require-correctness", "-report", gpu_prod / "compare.json"],
                       capture_output=True, check=True)
        with patch.dict(os.environ, GITHUB_SHA=head, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(gpu_prod, "gpu", "PASS")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for p in gpu_prod.rglob("*"):
                    if p.is_file():
                        z.write(p, p.relative_to(gpu_prod).as_posix())
            blob = buf.getvalue()
            record = evidence.unpack(blob, "sha256:" + evidence.digest(blob), "gpu", self.root / "gpu")
        job_art = next(a for a in record["artifacts"] if a["path"] == "gpu/job/job.json")
        self.assertEqual(job_art["kind"], "log")
        doc = {k: plan[k] for k in ("schema_version", "base_sha", "candidate_sha", "plan_sha256")}
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        trusted = self.root / "trusted-baselines.json"
        evidence.write(trusted, {"schema_version": 1, "baselines": {"gpu": [
            a["sha256"] for a in record["artifacts"] if a["kind"] == "baseline_report"]}})
        res = subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                              self.root / "evidence.json", "-artifact-root", self.root,
                              "-trusted-baselines", trusted,
                              "-report", self.root / "decision-gpu.json"], capture_output=True)
        self.assertEqual(res.returncode, 2)  # other suites still missing
        gpu_outcome = next(s for s in json.loads((self.root / "decision-gpu.json").read_bytes())["suites"] if s["suite"] == "gpu")
        self.assertTrue(gpu_outcome["accepted"], msg=gpu_outcome)

    def test_tpu_not_run_propagates_reason_and_blocks_release(self):
        plan_bytes = subprocess.check_output(
            ["go", "run", "./cmd/qualplan", "-base", "a" * 40, "-head", "b" * 40],
            input=b"benchmarks/tpu/xla_runner.py\0")
        plan = json.loads(plan_bytes)
        self.plan_path.write_bytes(plan_bytes)
        (self.producer / "tests.log").unlink()
        (self.producer / "go-test.json").unlink()
        reason = "Real TPU unavailable (no silent CPU fallback)"
        with patch.dict(os.environ, PLAN_DIGEST=plan["plan_sha256"]):
            evidence.pack(self.producer, "tpu", "NOT_RUN", reason)
            self.archive()
            record = evidence.unpack(self.blob, self.sha, "tpu", self.root / "tpu")
        self.assertEqual(record["status"], "NOT_RUN")
        self.assertEqual(record["reason"], reason)
        doc = {k: plan[k] for k in ("schema_version", "base_sha", "candidate_sha", "plan_sha256")}
        evidence.write(self.root / "evidence.json", dict(doc, suites=[record]))
        res = subprocess.run([self.cli, "release", "-plan", self.plan_path, "-evidence",
                              self.root / "evidence.json", "-artifact-root", self.root,
                              "-report", self.root / "decision-tpu-nr.json"], capture_output=True)
        self.assertEqual(res.returncode, 2)
        decision = json.loads((self.root / "decision-tpu-nr.json").read_bytes())
        self.assertEqual(decision["verdict"], "INCOMPLETE")
