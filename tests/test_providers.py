"""Offline checks for endpoint selection, workflow exports and lab entry points."""
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import model_config as config
from render_n8n import render
from create_langflow_labs import NodeFactory


LAN = dict(LLM_PROVIDER="openai", LLM_BASE_URL="http://lan.invalid/v1/", OPENAI_MODEL="sample",
           LLM_API_KEY="test-secret", LLM_THINK="false", LLM_TIMEOUT="42", LLM_RETRIES="0")


@patch.dict(os.environ, LAN, clear=True)
class ProviderTests(unittest.TestCase):
    def test_explicit_switch(self):
        os.environ.update(GEMINI_BASE_URL="https://other.invalid/v1/", GEMINI_MODEL="alternate",
                          GEMINI_API_KEY="other-secret")
        chosen = config.endpoint()
        self.assertEqual(chosen.url, "http://lan.invalid/v1")
        self.assertEqual(chosen.model, "sample")
        self.assertEqual(chosen.client_options["timeout"], 42)
        self.assertEqual(chosen.retries, 0)
        self.assertNotIn("secret", repr(chosen))
        self.assertFalse(chosen.extra_body["chat_template_kwargs"]["enable_thinking"])
        os.environ["LLM_PROVIDER"] = "gemini"
        alternate = config.endpoint()
        self.assertEqual(alternate.model, "alternate")
        self.assertEqual(alternate.key, "other-secret")
        self.assertEqual(alternate.request_options, {})
        os.environ["LLM_MODEL"] = "override"
        self.assertEqual(config.endpoint().model, "override")
        self.assertEqual(config.endpoint("openai").model, "sample")

    def test_no_cloud_fallback(self):
        for key in ("LLM_PROVIDER", "OPENAI_MODEL", "LLM_BASE_URL", "LLM_API_KEY"):
            with patch.dict(os.environ, {key: ""}), self.assertRaisesRegex(ValueError, key):
                config.endpoint()
        for url in ("bad", "http://user:password@host", "http://host/?key=value"):
            with patch.dict(os.environ, LLM_BASE_URL=url), self.assertRaises(ValueError):
                config.endpoint()
        with patch.dict(os.environ, LLM_PROVIDER="gemini"), self.assertRaisesRegex(ValueError, "GEMINI"):
            config.endpoint()

    def test_image_conversion_preserves_state(self):
        messages = [{"role": "user", "content": "read", "images": ["YQ=="]}]
        result = config.vision_messages(messages)
        self.assertEqual(result[0]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,YQ==")
        self.assertEqual(messages[0]["images"], ["YQ=="])

    def test_langflow_model(self):
        factory = NodeFactory({"models_and_agents": {"Agent": {"template": {"model": {}}}}})
        os.environ["LANGFLOW_PROVIDER"] = "test-provider"
        node = factory.agent("Agent-a", 1, 2, "Hello")
        self.assertEqual(node["data"]["node"]["template"]["model"]["value"],
                         [{"name": "sample", "provider": "test-provider"}])
        self.assertNotIn("test-secret", json.dumps(node))

    def test_calculator(self):
        from mcp_tools_server.arithmetic import calculate

        self.assertEqual(calculate("15/100 * 2500"), 375)
        self.assertEqual(calculate("round(abs(-3.2)) + pow(2, 3)"), 11)
        for bad in ("value", "2 ** 5000", "sum([1, 2])", "1e200"):
            with self.assertRaises(ValueError):
                calculate(bad)

    def test_workflows(self):
        os.environ.update(OPENAI_MODEL="test's model", N8N_OPENAI_CREDENTIAL_ID="client-id",
                          N8N_LANGFUSE_CREDENTIAL_ID="trace-id", DOCKER_LANGFUSE_URL="http://ui.invalid")
        files = list((ROOT / "n8n/workflows").glob("lab*.json"))
        self.assertEqual(len(files), 14)
        snippets = []
        for path in files:
            with self.subTest(workflow=path.name):
                graph = render(path, config.endpoint())
                encoded = json.dumps(graph)
                for token in ("__WORKSHOP_", "__LANGFUSE_", "test-secret", "sk-lf-", "pk-lf-"):
                    self.assertNotIn(token, encoded)
                names = {node["name"] for node in graph["nodes"]}
                self.assertLessEqual(graph["connections"].keys(), names)
                for routes in graph["connections"].values():
                    for outputs in routes.values():
                        for connections in outputs:
                            for edge in connections:
                                self.assertIn(edge["node"], names)
                models, exports = 0, 0
                for node in graph["nodes"]:
                    params = node["parameters"]
                    if "jsCode" in params:
                        snippets.append("async function snippet() {\n" + params["jsCode"] + "\n}")
                    if node["type"].endswith(".lmChatOpenAi"):
                        models += 1
                        self.assertFalse(params["responsesApiEnabled"])
                        self.assertEqual(params["options"]["baseURL"], "http://lan.invalid/v1")
                        self.assertEqual(params["model"]["value"], "test's model")
                        self.assertEqual(node["credentials"]["openAiApi"]["id"], "client-id")
                    if node["name"].startswith("Export "):
                        exports += 1
                        self.assertTrue(params["url"].startswith("http://ui.invalid/api/public/"))
                        self.assertEqual(node["credentials"]["httpBasicAuth"]["id"], "trace-id")
                self.assertGreater(models, 0)
                self.assertEqual(exports, 2)
        if shutil.which("node"):
            subprocess.run(["node", "--check"], input="\n".join(snippets), text=True, check=True)

    def test_all_python_variants_share_model_selection(self):
        paths = [p for p in ROOT.glob("labs/lab*/*.py") if p.name != "mcp_server.py" and not p.name.startswith("_")]
        self.assertEqual(len(paths), 146)
        for path in paths:
            with self.subTest(lab=path.name):
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text)
                self.assertIn("_lab_common", text)
                self.assertIn("langfuse", text)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        self.assertNotIn(ast.unparse(node.func), {
                            "OpenAI", "ChatOpenAI", "OpenAIServerModel", "LiteLlm", "OpenAIChatModel",
                        })
