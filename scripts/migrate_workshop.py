"""One-time source migration of the duplicated lab adapters and n8n exports."""
import ast
import json
from pathlib import Path
import re
import uuid

ROOT = Path(__file__).resolve().parents[1]


def write(path, source):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(source)


def migrate_lab(path):
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    imports = {"MODEL", "get_provider"}
    edits = []
    for node in ast.parse(source).body:
        before = ast.get_source_segment(source, node)
        replacement = None
        start = node.lineno
        if isinstance(node, ast.Assign):
            name = ast.unparse(node.targets[0])
            if name == "_PROVIDER":
                replacement = "INSERT_WORKSHOP_IMPORTS"
            elif name in {"_PROVIDER_MODEL_VARS", "MODEL", "OLLAMA_BASE"}:
                replacement = ""
            elif isinstance(node.value, ast.Call):
                factory = {"OpenAIChatModel": "get_pydantic_model", "LiteLlm": "get_adk_model",
                           "OpenAIServerModel": "get_smolagents_model"}.get(ast.unparse(node.value.func))
                if factory:
                    imports.add(factory)
                    replacement = f"{name} = {factory}()"
        elif isinstance(node, ast.If) and before.startswith('if _PROVIDER == "ollama"'):
            name = ast.unparse(node.body[-1].targets[0])
            factory = "get_smolagents_model" if "OpenAIServerModel" in before else "get_pydantic_model"
            imports.add(factory)
            replacement = f"{name} = {factory}()"
        elif isinstance(node, ast.FunctionDef):
            factory = {"_build_chat_model": "get_langchain_chat_model",
                       "_get_smolagents_model": "get_smolagents_model",
                       "_get_pydantic_model": "get_pydantic_model"}.get(node.name)
            if factory:
                imports.add(factory)
                replacement = f"{node.name} = {factory}"
            if node.name.startswith("call_llm"):
                replacement = ""
            if node.name.startswith("traced_llm_call"):
                imports.add("traced_llm_call")
                replacement = "" if node.name == "traced_llm_call" else node.name + " = traced_llm_call"
                if node.decorator_list:
                    start = node.decorator_list[0].lineno
        elif isinstance(node, ast.ImportFrom) and node.module in (
            "pydantic_ai.models.openai", "pydantic_ai.providers.openai", "pydantic_ai.providers.ollama",
            "google.adk.models.lite_llm", "langchain_openai"
        ):
            replacement = ""
        if replacement is not None:
            edits.append((start - 1, node.end_lineno, replacement))
    for start, end, value in reversed(edits):
        lines[start:end] = [value] if value else []
    new = "\n".join(lines)
    bootstrap = ('sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))\n'
                 'from labs._lab_common import ' + ", ".join(sorted(imports)) + '\n\n_PROVIDER = get_provider()')
    new = new.replace("INSERT_WORKSHOP_IMPORTS", bootstrap)
    new = new.replace(", OpenAIServerModel", "").replace("OpenAIServerModel, ", "")
    new = re.sub(r"(?i)self-contained script[^\n]*", "Inline workflow with shared provider configuration.", new)
    new = new.replace("raw Ollama HTTP calls", "the configured model")
    new = new.replace("Self-contained version of the deep-agent lab — no imports from shared\nproject modules, inline prompts", "Deep-agent lab with shared model configuration, inline prompts")
    new = re.sub(r"\n{4,}", "\n\n\n", new)
    if not re.search(r"\brequests\.", new):
        new = new.replace(", requests\n", "\n").replace("\nimport requests\n", "\n")
    ast.parse(new)
    if "OLLAMA_BASE" in new or "gemma4:e2b" in new:
        raise ValueError(path)
    return new + "\n"


def migrate_flow(path):
    flow = json.loads(path.read_bytes())
    for node in flow["nodes"]:
        if node["type"].endswith(".lmChatOllama"):
            node["type"] = "@n8n/n8n-nodes-langchain.lmChatOpenAi"
            node["typeVersion"] = 1.2
            node.pop("credentials", None)
            node["parameters"] = {"model": {"__rl": True, "value": "__WORKSHOP_MODEL__", "mode": "id"},
                                  "options": {"temperature": "__WORKSHOP_TEMPERATURE__"}}
        if node["name"] == "Send All to Langfuse":
            prepare = node
    code = prepare["parameters"]["jsCode"]
    code = code.replace("'gemma4:e2b'", "'__WORKSHOP_MODEL__'")
    code = code[:code.index("const send =")] + code[code.index("const scores ="):code.index("const scoreResponse =")]
    prepare["parameters"]["jsCode"] = code + """
return [{json: {data: d, traceId, scores, traces: {resourceSpans: [{scopeSpans: [{spans}]}]}}}];"""
    x, y = prepare["position"]
    prev = prepare["name"]
    edges = flow["connections"]
    rest = edges.pop(prev, None)
    for index, (name, route, payload) in enumerate([
        ("Export observations", "otel/v1/traces", "$json.traces"),
        ("Export scores", "scores", "$('Prepare telemetry').first().json.scores"),
        ("Check export", "", ""),
    ], 1):
        edges[prev] = {"main": [[{"node": name, "type": "main", "index": 0}]]}
        prev = name
        params = {"method": "POST", "url": "__LANGFUSE_URL__/api/public/" + route,
                  "authentication": "genericCredentialType", "genericAuthType": "httpBasicAuth",
                  "sendHeaders": True, "headerParameters": {"parameters": [
                      {"name": "x-langfuse-ingestion-version", "value": "4"}]},
                  "sendBody": True, "specifyBody": "json", "jsonBody": "={{ " + payload + " }}", "options": {}}
        if not route:
            params = {"jsCode": """const result = $input.first().json;
if (result.rejected > 0) throw new Error('Langfuse rejected scores');
const original = $('Prepare telemetry').first().json;
return [{json: {...original.data, traceId: original.traceId, langfuseResponse: result}}];"""}
        flow["nodes"].append({"id": str(uuid.uuid5(uuid.NAMESPACE_URL, path.name + name)),
                              "name": name, "position": [x + 240 * index, y],
                              "type": "n8n-nodes-base." + ("httpRequest" if route else "code"),
                              "typeVersion": 4.2 if route else 2, "parameters": params})
    if rest:
        edges[prev] = rest
    new = json.dumps(flow, ensure_ascii=False, indent=2)
    new = new.replace("Send All to Langfuse", "Prepare telemetry").replace("Ollama", "Workshop")
    if "Basic " in new or "gemma4:" in new:
        raise ValueError(path)
    return new + "\n"


if __name__ == "__main__":
    files = {path: migrate_lab(path) for path in (ROOT / "labs").glob("lab*/*_barebone.py")}
    files.update({path: migrate_flow(path) for path in (ROOT / "n8n/workflows").glob("*.json")})
    for path, content in files.items():
        write(path, content)
    print("Updated", len(files), "files")
