"""
Lab 11 - GraphRAG (Pydantic AI) [BAREBONE]

Graph-based Retrieval-Augmented Generation:
  1. Build a knowledge graph from documents (entity extraction)
  2. Agent uses tools to query entities and traverse the graph
  3. Collect connected documents via graph traversal
  4. Generate a grounded answer citing document IDs

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agent with raw Ollama HTTP calls and Langfuse tracing.
"""

import os, sys, json, re, time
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
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel

if _PROVIDER == "ollama":
    from pydantic_ai.providers.ollama import OllamaProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
elif _PROVIDER == "gcp":
    from pydantic_ai.providers.openai import OpenAIProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OpenAIProvider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"],
    ))
else:
    from pydantic_ai.providers.openai import OpenAIProvider
    _pyd_model = OpenAIChatModel(MODEL, provider=OpenAIProvider())

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab11_graphrag.json")
with open(_data_path, encoding="utf-8") as f:
    _lab11_data = json.load(f)
DOCUMENTS = _lab11_data["documents"]
QUERIES = _lab11_data["queries"]

FRAMEWORK = "pydantic-ai"

SYSTEM_PROMPT = _load_prompt("lab11_graphrag_system", """You are a research assistant that answers questions using a knowledge graph built from a document corpus.

Your workflow:
1. Extract key entities from the user's question
2. Look up those entities in the knowledge graph
3. Traverse graph relationships to find connected entities and their source documents
4. Generate a comprehensive answer grounded ONLY in the retrieved documents
5. Include document references (cite doc IDs) in your answer

Rules:
- ONLY use information from documents retrieved via graph traversal. Do not use prior knowledge.
- If no relevant entities or documents are found, say "I could not find relevant information in the knowledge graph."
- Always cite which documents you used (e.g., [doc01], [doc02]).
- Be concise but thorough.""")

EXTRACT_PROMPT = _load_prompt("lab11_extract_entities", """You are an entity extraction system. Given a document, extract the key entities and their relationships.
Respond with ONLY a JSON array:
[{"entity": "name", "type": "type", "relationships": [{"target": "other", "relation": "relation_type"}]}]""")


def call_llm(messages, max_tokens=2048, temperature=0.7):
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"]})
                continue
            contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg.get("content", "")}]})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(input=messages, model=MODEL, metadata={"provider": _PROVIDER})
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Knowledge Graph ──────────────────────────────────────────────────────

class KnowledgeGraph:
    def __init__(self):
        self.entities = {}
        self.edges = []
        self.communities = {}

    def add_entity(self, name, entity_type, doc_id):
        key = name.lower()
        if key not in self.entities:
            self.entities[key] = {"name": name, "type": entity_type, "doc_ids": set()}
        self.entities[key]["doc_ids"].add(doc_id)

    def add_edge(self, source, relation, target, doc_id):
        self.edges.append((source.lower(), relation, target.lower(), doc_id))

    def find_entity(self, name):
        key = name.lower()
        if key in self.entities:
            return [self.entities[key]]
        return [ent for k, ent in self.entities.items() if key in k or k in key]

    def traverse(self, entity_name, max_hops=2):
        start = entity_name.lower()
        visited, doc_ids = set(), set()
        queue = [(start, 0)]
        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_hops:
                continue
            visited.add(current)
            if current in self.entities:
                doc_ids.update(self.entities[current]["doc_ids"])
            for src, _, tgt, did in self.edges:
                if src == current and tgt not in visited:
                    doc_ids.add(did)
                    queue.append((tgt, depth + 1))
                elif tgt == current and src not in visited:
                    doc_ids.add(did)
                    queue.append((src, depth + 1))
        return doc_ids, visited

    def detect_communities(self):
        visited, cid = set(), 0
        self.communities = {}
        for ek in self.entities:
            if ek not in visited:
                comp = set()
                q = [ek]
                while q:
                    n = q.pop(0)
                    if n in comp:
                        continue
                    comp.add(n)
                    for s, _, t, _ in self.edges:
                        if s == n and t not in comp:
                            q.append(t)
                        elif t == n and s not in comp:
                            q.append(s)
                visited.update(comp)
                self.communities[cid] = list(comp)
                cid += 1


@observe(name="build-knowledge-graph")
def build_knowledge_graph(documents):
    kg = KnowledgeGraph()
    for doc in documents:
        messages = [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": f"Document [{doc['id']}] {doc['title']}:\n{doc['content']}"},
        ]
        content = traced_llm_call(messages, temperature=0.1)
        try:
            m = re.search(r'\[[\s\S]*\]', content)
            if m:
                for ent in json.loads(m.group()):
                    name = ent.get("entity", "")
                    if name:
                        kg.add_entity(name, ent.get("type", "Concept"), doc["id"])
                        for r in ent.get("relationships", []):
                            target = r.get("target", "")
                            if target:
                                kg.add_entity(target, "Concept", doc["id"])
                                kg.add_edge(name, r.get("relation", "related_to"), target, doc["id"])
        except (json.JSONDecodeError, TypeError):
            pass
    kg.detect_communities()
    langfuse.update_current_span(output={"entities": len(kg.entities), "edges": len(kg.edges), "communities": len(kg.communities)})
    return kg


_last_traversal_info = {}
KNOWLEDGE_GRAPH = KnowledgeGraph()

agent = Agent(_pyd_model, system_prompt=SYSTEM_PROMPT)

@agent.tool_plain
def query_knowledge_graph(entity: str) -> str:
    """Look up an entity in the knowledge graph and traverse connections to find relevant source documents (up to 2 hops)."""
    global _last_traversal_info
    matches = KNOWLEDGE_GRAPH.find_entity(entity)
    if not matches:
        return f"Entity '{entity}' not found in knowledge graph."
    all_doc_ids, all_traversed = set(), set()
    for match in matches:
        dids, visited = KNOWLEDGE_GRAPH.traverse(match["name"], max_hops=2)
        all_doc_ids.update(dids)
        all_traversed.update(visited)
    doc_map = {d["id"]: d for d in DOCUMENTS}
    docs = [doc_map[did] for did in all_doc_ids if did in doc_map]
    _last_traversal_info.setdefault("doc_ids", set()).update(all_doc_ids)
    _last_traversal_info.setdefault("traversed", set()).update(all_traversed)
    if not docs:
        return f"Entity '{entity}' found but no connected documents."
    return f"Graph traversal from '{entity}':\n\n" + "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


@agent.tool_plain
def list_graph_communities() -> str:
    """List the communities (clusters of related entities) in the knowledge graph."""
    parts = []
    for cid, members in KNOWLEDGE_GRAPH.communities.items():
        names = [KNOWLEDGE_GRAPH.entities.get(m, {}).get("name", m) for m in members[:8]]
        parts.append(f"Community {cid}: {', '.join(names)}")
    return "\n".join(parts) if parts else "No communities detected."


@observe(name="graphrag-agent", as_type="agent")
def run_graphrag(query_data: dict) -> dict:
    global _last_traversal_info
    _last_traversal_info = {}
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])
    langfuse.update_current_span(input=query, metadata={"pattern": "graphrag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")})

    t0 = time.perf_counter()
    result = agent.run_sync(
        f"Answer this question by querying the knowledge graph. Cite document IDs.\n\nQuestion: {query}",
        model_settings=ModelSettings(max_tokens=2048, temperature=0.7),
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    doc_ids = list(_last_traversal_info.get("doc_ids", set()))
    traversed = list(_last_traversal_info.get("traversed", set()))

    coverage = sum(1 for eid in expected_ids if eid in doc_ids) / len(expected_ids) if expected_ids else 1.0
    score_trace("entity-coverage", coverage, comment=f"Expected: {expected_ids}, Found: {doc_ids}")
    score_trace("graph-depth", float(len(traversed)), comment=f"Traversed {len(traversed)} entities")
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN", comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms")
    score_trace("doc-count", float(len(doc_ids)), comment=f"Retrieved {len(doc_ids)} docs via graph")

    langfuse.update_current_span(output=answer, metadata={"coverage": coverage, "traversed": len(traversed), "doc_ids": doc_ids, "elapsed_s": round(elapsed, 2)})
    return {"answer": answer, "entity_coverage": coverage, "traversed_entities": traversed, "doc_ids": doc_ids, "grounded": grounded}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 11: GraphRAG (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    print("\n  Building knowledge graph from documents...")
    with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK, "barebone", "build-graph"], metadata={"pattern": "graphrag"}):
        t0 = time.perf_counter()
        KNOWLEDGE_GRAPH = build_knowledge_graph(DOCUMENTS)
        print(f"  [build-graph] {time.perf_counter() - t0:.2f}s")
    print(f"  Graph: {len(KNOWLEDGE_GRAPH.entities)} entities, {len(KNOWLEDGE_GRAPH.edges)} edges, {len(KNOWLEDGE_GRAPH.communities)} communities")

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{qd.get('difficulty', '?')}]")
        print(f"  Input: {qd['query']}")
        with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK, "barebone"], metadata={"pattern": "graphrag"}):
            result = run_graphrag(qd)
        print(f"  Graph docs: {result['doc_ids']}")
        print(f"  Coverage: {result['entity_coverage']:.2f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
