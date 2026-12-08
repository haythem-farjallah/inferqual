import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import kube_job


def _load_job_report_module():
    path = Path(__file__).resolve().parents[1] / "job-report.py"
    spec = importlib.util.spec_from_file_location("inferqual_job_report", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class PlannerCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.binary = Path(cls.tmp.name) / "qualplan"
        subprocess.run(["go", "build", "-o", cls.binary, "./cmd/qualplan"], check=True)

    def test_paths_and_reasons(self):
        data = b"docs/has spaces.md\0benchmarks/gpu/run.py\0"
        run = subprocess.run([self.binary, "-base", "a" * 40, "-head", "b" * 40], input=data, capture_output=True, check=True)
        plan = json.loads(run.stdout)
        self.assertEqual(plan["required"], ["unit", "cpu", "gpu", "kubernetes"])
        self.assertEqual(plan["reasons"]["unit"], ["benchmarks/gpu/run.py", "docs/has spaces.md"])

    def test_rejects_invalid_input(self):
        for data in [b"", b"README.md", b"../bad\0"]:
            with self.subTest(data=data):
                run = subprocess.run([self.binary, "-base", "a" * 40, "-head", "b" * 40], input=data, capture_output=True)
                self.assertEqual(run.returncode, 2)
                self.assertFalse(run.stdout)

    def test_git_plan_artifacts_include_both_rename_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            env = dict(os.environ, GIT_DIR=str(work / ".git"), GIT_WORK_TREE=tmp)

            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=Test",
                                               "-c", "user.email=test@example.invalid",
                                               "-c", "commit.gpgsign=false", *args],
                                              cwd=tmp, env=env, text=True).strip()

            git("init", "-q")
            (work / "docs").mkdir()
            (work / "docs/old name.md").write_text("fixture")
            git("add", ".")
            git("commit", "-qm", "base")
            base = git("rev-parse", "HEAD")
            git("mv", "docs/old name.md", "docs/new name.md")
            git("commit", "-qm", "candidate")
            head = git("rev-parse", "HEAD")
            out = work / "out"
            subprocess.run(["scripts/plan.sh", base, head, str(out)], env=env, check=True)
            self.assertEqual((out / "revisions.txt").read_text().splitlines(), [base, head])
            self.assertEqual((out / "paths.z").read_bytes(), b"docs/new name.md\0docs/old name.md\0")
            self.assertEqual(json.loads((out / "plan.json").read_text())["required"], ["unit"])


class JobTests(unittest.TestCase):
    def test_profiles(self):
        for suite, resource in [("gpu", "nvidia.com/gpu"), ("tpu", "google.com/tpu")]:
            pod = kube_job.render(suite, "test", 2, ["group=lab"])["spec"]["template"]["spec"]
            self.assertFalse(pod["automountServiceAccountToken"])
            self.assertEqual(pod["nodeSelector"]["group"], "lab")
            for value in pod["containers"][0]["resources"].values():
                self.assertEqual(value[resource], "2")

    def test_invalid_report_stream(self):
        record = 'INFERQUAL_REPORT {"workload":{"device":"cpu"}}'
        for log, device in [("", "cpu"), (record + "\n" + record, "cpu"), (record, "cuda")]:
            with self.assertRaises(ValueError):
                kube_job.extract(log, device)

    def test_completed_job_saves_final_k8s_job_status(self):
        responses = [
            "job.batch/example",
            '{"apiVersion":"batch/v1","kind":"Job","metadata":{"name":"example"},"status":{"succeeded":1,"failed":0,"conditions":[{"type":"Complete","status":"True"}]}}',
            'INFERQUAL_REPORT {"workload":{"device":"cpu"},"status":"PASS"}',
            '{"items":[]}',
            "",
        ]
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            run.side_effect = [subprocess.CompletedProcess([], 0, stdout=r) for r in responses]
            out = Path(tmp) / "job"
            kube_job.execute(kube_job.render("cpu", "test"), "test", out)
            saved_job = json.loads((out / "job.json").read_text())
            self.assertEqual(saved_job["status"]["succeeded"], 1)
            self.assertEqual(saved_job["status"]["conditions"][0]["type"], "Complete")

    def test_failed_job_collects_diagnostics_and_deletes(self):
        responses = ["job.batch/example", '{"status":{"conditions":[{"type":"Failed","status":"True"}]}}',
                     'INFERQUAL_REPORT {"workload":{"device":"cpu"},"status":"FAIL"}',
                     '{"items":[]}', ""]
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            run.side_effect = [subprocess.CompletedProcess([], 0, stdout=r) for r in responses]
            out = Path(tmp) / "job"
            with self.assertRaisesRegex(RuntimeError, "Job failed"):
                kube_job.execute(kube_job.render("cpu", "test"), "test", out)
            self.assertIn("delete", run.call_args.args[0])
            self.assertTrue((out / "pods.json").exists())
            self.assertEqual(json.loads((out / "candidate.json").read_text())["status"], "FAIL")

    def test_timeout_collects_diagnostics_and_deletes(self):
        responses = ["job.batch/example", '{"items":[]}', ""]
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as run:
            run.side_effect = [subprocess.CompletedProcess([], 0, stdout=r) for r in responses]
            out = Path(tmp) / "job"
            with patch("scripts.kube_job.time.monotonic", side_effect=[0, 331]):
                with self.assertRaises(TimeoutError):
                    kube_job.execute(kube_job.render("cpu", "test"), "test", out)
            self.assertIn("delete", run.call_args.args[0])
            self.assertTrue((out / "pods.json").exists())
            self.assertFalse((out / "candidate.json").exists())


class JobReportProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.job_report = _load_job_report_module()
        self.commit = "a" * 40

    def _base_doc(self):
        return {"provenance": {"git_commit": None, "git_dirty": None}}

    def test_missing_empty_and_invalid_git_dirty_stay_none(self):
        cases = [
            ("missing", {"INFERQUAL_GIT_COMMIT": self.commit}),
            ("empty", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": ""}),
            ("whitespace", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "   "}),
            ("invalid_zero", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "0"}),
            ("invalid_one", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "1"}),
            ("invalid_no", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "no"}),
            ("invalid_yes", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "yes"}),
            ("invalid_clean", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "clean"}),
            ("invalid_word", {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": "invalid"}),
        ]
        for label, env in cases:
            with self.subTest(case=label):
                doc = self.job_report.apply_container_provenance(self._base_doc(), env=env)
                self.assertEqual(doc["provenance"]["git_commit"], self.commit)
                self.assertIsNone(doc["provenance"]["git_dirty"])

    def test_explicit_true_and_false_git_dirty_values(self):
        for raw, expected in [("true", True), (" TRUE ", True), ("false", False), (" FALSE ", False)]:
            with self.subTest(raw=raw):
                env = {"INFERQUAL_GIT_COMMIT": self.commit, "INFERQUAL_GIT_DIRTY": raw}
                doc = self.job_report.apply_container_provenance(self._base_doc(), env=env)
                self.assertEqual(doc["provenance"]["git_commit"], self.commit)
                self.assertIs(doc["provenance"]["git_dirty"], expected)

    def test_dockerfile_does_not_default_git_dirty_to_false(self):
        dockerfile = (Path(__file__).resolve().parents[2] / "deploy/kubernetes/Dockerfile").read_text()
        self.assertIn('ARG INFERQUAL_GIT_DIRTY=""', dockerfile)
        self.assertNotIn('ARG INFERQUAL_GIT_DIRTY="false"', dockerfile)
        self.assertNotIn("ARG INFERQUAL_GIT_DIRTY=false", dockerfile)
