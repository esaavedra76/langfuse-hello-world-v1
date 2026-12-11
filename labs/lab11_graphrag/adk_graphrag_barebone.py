"""
Lab 11 - GraphRAG (Google ADK) [BAREBONE]

Graph-based RAG with Google ADK LlmAgent. Self-contained — no imports
from shared project modules.
"""

import asyncio
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

DOCUMENTS = [
    {"id": "D01", "title": "Python", "content": "Python was created by Guido van Rossum in 1991. It is a general-purpose high-level language."},
    {"id": "D02", "title": "Django", "content": "Django is a Python web framework. It follows the MVT architecture."},
    {"id": "D03", "title": "FastAPI", "content": "FastAPI is a modern Python web framework for building APIs with type hints."},
    {"id": "D04", "title": "Kubernetes", "content": "Kubernetes was developed by Google for container orchestration."},
    {"id": "D05", "title": "Docker", "content": "Docker is a containerization platform. Containers are orchestrated by Kubernetes."},
]

QUERIES = [
    {"query": "Which Python web frameworks are in the knowledge base?", "expected_doc_ids": ["D02", "D03"], "expected_answer_contains": ["Django", "FastAPI"]},
    {"query": "What connects Docker and Kubernetes?", "expected_doc_ids": ["D04", "D05"], "expected_answer_contains": ["container"]},
]

EXTRACT_PROMPT = _load_prompt("lab11_extract_entities", 'Extract entities and relationships. Return JSON array: [{"entity":"X","type":"Person/Tech/Concept","relationships":[{"target":"Y","relation":"created_by"}]}]')
SYSTEM_PROMPT = _load_prompt("lab11_graphrag_system", "You are a GraphRAG agent. Use query_knowledge_graph for each key entity in the question. Ground answers only in retrieved docs. Cite doc IDs.")

FRAMEWORK = "google-adk"


def call_llm(messages, max_tokens=2048, temperature=0.7):
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(input=messages, model=MODEL, metadata={"provider": _PROVIDER})
    c = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=c)
    return c


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


class KnowledgeGraph:
    def __init__(self):
        self.entities = {}; self.edges = []; self.communities = {}

    def add_entity(self, name, etype, doc_id):
        k = name.lower()
        self.entities.setdefault(k, {"name": name, "type": etype, "doc_ids": set()})
        self.entities[k]["doc_ids"].add(doc_id)

    def add_edge(self, s, r, t, d):
        self.edges.append((s.lower(), r, t.lower(), d))

    def find_entity(self, name):
        k = name.lower()
        if k in self.entities: return [self.entities[k]]
        return [e for kk, e in self.entities.items() if k in kk or kk in k]

    def traverse(self, name, max_hops=2):
        start = name.lower(); vis = set(); docs = set(); q = [(start, 0)]
        while q:
            c, d = q.pop(0)
            if c in vis or d > max_hops: continue
            vis.add(c)
            if c in self.entities: docs.update(self.entities[c]["doc_ids"])
            for s, _, t, did in self.edges:
                if s == c and t not in vis: docs.add(did); q.append((t, d + 1))
                elif t == c and s not in vis: docs.add(did); q.append((s, d + 1))
        return docs, vis


def build_kg(documents):
    kg = KnowledgeGraph()
    for doc in documents:
        c = traced_llm_call(
            [{"role": "system", "content": EXTRACT_PROMPT},
             {"role": "user", "content": f"[{doc['id']}] {doc['title']}: {doc['content']}"}],
            temperature=0.1,
        )
        try:
            m = re.search(r'\[[\s\S]*\]', c)
            if m:
                for e in json.loads(m.group()):
                    n = e.get("entity", "")
                    if not n: continue
                    kg.add_entity(n, e.get("type", "Concept"), doc["id"])
                    for rel in e.get("relationships", []):
                        t = rel.get("target", "")
                        if t:
                            kg.add_entity(t, "Concept", doc["id"])
                            kg.add_edge(n, rel.get("relation", "related_to"), t, doc["id"])
        except (json.JSONDecodeError, TypeError):
            pass
    return kg


_last_info: dict = {}
KG = KnowledgeGraph()


def query_knowledge_graph(entity: str) -> str:
    """Look up an entity and traverse its connections.

    Args:
        entity: The entity name.
    """
    global _last_info
    matches = KG.find_entity(entity)
    if not matches: return f"Entity '{entity}' not found."
    doc_ids = set(); visited = set()
    for m in matches:
        d, v = KG.traverse(m["name"])
        doc_ids.update(d); visited.update(v)
    dm = {d["id"]: d for d in DOCUMENTS}
    docs = [dm[d] for d in doc_ids if d in dm]
    _last_info.setdefault("doc_ids", set()).update(doc_ids)
    _last_info.setdefault("traversed", set()).update(visited)
    if not docs: return f"Entity '{entity}' has no connected docs."
    return f"Traversal from '{entity}':\n" + "\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
agent = LlmAgent(
    name="graphrag_agent",
    model=model,
    instruction=SYSTEM_PROMPT,
    tools=[query_knowledge_graph],
)


def run_agent(agent, text, *, app):
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for ev in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="graphrag-agent", as_type="agent")
def run_graphrag(qd: dict) -> dict:
    global _last_info; _last_info = {}
    query = qd["query"]
    expected_ids = qd.get("expected_doc_ids", [])
    expected_terms = qd.get("expected_answer_contains", [])
    langfuse.update_current_span(input=query, metadata={"pattern": "graphrag", "framework": FRAMEWORK})
    t0 = time.perf_counter()
    prompt = f"Use query_knowledge_graph for entities in this question. Cite doc IDs.\n\nQuestion: {query}"
    answer = run_agent(agent, prompt, app="lab11-barebone")
    elapsed = time.perf_counter() - t0

    doc_ids = list(_last_info.get("doc_ids", set()))
    traversed = list(_last_info.get("traversed", set()))
    coverage = (sum(1 for e in expected_ids if e in doc_ids) / len(expected_ids)) if expected_ids else 1.0
    score_trace("entity-coverage", coverage)
    score_trace("graph-depth", float(len(traversed)))
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")
    langfuse.update_current_span(output=answer, metadata={"doc_ids": doc_ids, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "entity_coverage": coverage, "traversed_entities": traversed,
            "doc_ids": doc_ids, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 11: GraphRAG (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    print("\n  Building knowledge graph...")
    with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK, "barebone", "build-graph"]):
        KG = build_kg(DOCUMENTS)
    print(f"  Graph: {len(KG.entities)} entities, {len(KG.edges)} edges")

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}  Q{i}: {qd['query']}")
        with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK, "barebone"]):
            r = run_graphrag(qd)
        print(f"  Graph docs: {r['doc_ids']} | Coverage: {r['entity_coverage']:.2f}")
        print(f"  [Answer] {r['answer'][:300]}")

    langfuse.flush()
    print("=" * 70)
