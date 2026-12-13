"""Offline exercises and install checks. Docker tests require only the Compose CLI."""

import ast
import importlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from labs.first_agent import solve, verify_trace
from scripts import install_langfuse as install


class FirstAgentTests(unittest.TestCase):
    def test_verify_waits_for_second_lookup(self):
        client = Mock()
        rows = [SimpleNamespace(name=name) for name in ("first-agent", "lookup", "lookup")]
        get_many = client.api.observations.get_many
        get_many.side_effect = [SimpleNamespace(data=rows[:2]), SimpleNamespace(data=rows)]
        with patch("labs.first_agent.time.sleep"):
            verify_trace(client, "abc", ["lookup", "lookup"])
        self.assertEqual(get_many.call_count, 2)
        get_many.assert_called_with(trace_id="abc", fields="core,basic")

    def test_routes_and_stop_conditions(self):
        for ticket, budget, failure, status, actions in [
            ("charge A17", 4, False, "awaiting_review", ["route", "lookup", "request-review"]),
            ("charge B42", 4, False, "answered", ["route", "lookup", "reply"]),
            ("charge X", 4, False, "missing_order", ["route", "lookup", "ask"]),
            ("login error", 4, False, "escalated", ["route", "handoff"]),
            ("charge A17", 3, True, "budget_exhausted", ["route", "lookup", "lookup", "stop"]),
            ("charge A17", 4, True, "awaiting_review", ["route", "lookup", "lookup", "request-review"]),
        ]:
            with self.subTest(ticket=ticket, budget=budget):
                seen = []
                result = solve(ticket, budget, failure, lambda name, *_: seen.append(name))
                self.assertEqual((result, seen), (status, actions))


class InstallerTests(unittest.TestCase):
    def test_create_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            install.create_env(path)
            original = path.read_bytes()
            self.assertNotIn(b"sk-lf-hello-world", original)
            self.assertNotIn(b"changeme", original)
            self.assertRegex(original, rb"WORKSHOP_ENCRYPTION_KEY=[0-9a-f]{64}\n")
            with self.assertRaises(FileExistsError):
                install.create_env(path)
            self.assertEqual(original, path.read_bytes())

    @unittest.skipUnless(shutil.which("docker"), "Compose CLI unavailable")
    def test_generated_secrets_reach_consumers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            install.create_env(path)
            install.check_config(path)
            data = json.loads(install.docker(*install.COMPOSE, "--env-file", str(path), "config", "--format", "json"))
            services = data["services"]
            web = services["langfuse-web"]["environment"]
            self.assertTrue(services["postgres"]["environment"]["POSTGRES_PASSWORD"] in web["DATABASE_URL"])
            self.assertTrue(services["clickhouse"]["environment"]["CLICKHOUSE_PASSWORD"] == web["CLICKHOUSE_PASSWORD"])
            self.assertTrue(services["minio"]["environment"]["MINIO_ROOT_PASSWORD"] == web["LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY"])
            self.assertTrue(web["REDIS_AUTH"] in services["redis"]["command"])
            self.assertNotIn("LANGFUSE_SECRET_KEY", services["n8n"]["environment"])
            for name in ["langflow", "a2a-server"]:
                self.assertTrue(services[name]["environment"]["LANGFUSE_SECRET_KEY"] == web["LANGFUSE_INIT_PROJECT_SECRET_KEY"])

    def test_remote_target_rejected(self):
        with patch.object(install, "docker", return_value="LANGFUSE_HOST=https://example.org"):
            with self.assertRaises(ValueError):
                install.check_config(install.EXAMPLE)

    def test_both_health_probes_required(self):
        with patch.object(install, "build_opener") as opener:
            response = opener.return_value.open.return_value.__enter__.return_value
            response.status = 200
            response.url = install.PROBES[0]
            with self.assertRaises(TimeoutError):
                install.wait_ready(0)
            self.assertEqual(opener.return_value.open.call_count, 2)

    def test_setup_rejects_404(self):
        with patch.object(sys, "path", [str(install.ROOT / "scripts"), *sys.path]), patch.dict(
            "os.environ", {"LLM_PROVIDER": "openai", "OPENAI_MODEL": "offline-test"}
        ):
            setup = importlib.import_module("scripts.00_setup")
        with patch.object(setup.requests, "get") as get, patch.object(setup.time, "sleep"):
            get.return_value.status_code = 404
            with self.assertRaises(SystemExit):
                setup.wait_for_service("Langfuse", install.PROBES[0], max_retries=1)


class WorkshopContentTests(unittest.TestCase):
    def test_standard_lab_inputs(self):
        for script in (install.ROOT / "labs").glob("lab*/*.py"):
            for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                folder = {"load_prompt": "prompts", "load_json": "prompts",
                          "load_user_inputs": "synthetic_data/user_inputs"}.get(node.func.id)
                if folder and node.args and isinstance(node.args[0], ast.Constant):
                    path = install.ROOT / folder / node.args[0].value
                    with self.subTest(script=script.name, file=path.name):
                        content = path.read_text(encoding="utf-8")
                        if path.suffix == ".json":
                            json.loads(content)

    def test_walkthrough_coverage(self):
        guide = (install.ROOT / "docs/first-steps.md").read_text(encoding="utf-8")
        reference = (install.ROOT / "docs/labs-guide.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^## Lab (\d+)", reference, re.M), [f"{n:02}" for n in range(1, 16)])
        for target in re.findall(r"\]\(([^)#]+)", guide):
            if not target.startswith("http"):
                self.assertTrue((install.ROOT / "docs" / target).exists(), target)
        paths = re.findall(r"(?:labs|scripts|synthetic_data)/[\w/]+\.py", guide)
        for path in paths:
            self.assertTrue((install.ROOT / path).is_file(), path)
        self.assertEqual({p[8:10] for p in paths if p.startswith("labs/lab")}, {f"{n:02}" for n in range(1, 16)})
        for demo in (install.ROOT / "scripts").glob("[01][0-9]_*.py"):
            self.assertIn(demo.name, guide)
