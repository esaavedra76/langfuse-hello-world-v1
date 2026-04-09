"""
Lab 11 - GraphRAG (LangGraph) [BAREBONE]

Graph-based Retrieval-Augmented Generation:
  1. Build a knowledge graph from documents (entity extraction)
  2. Extract entities from user query
  3. Traverse the knowledge graph to find connected documents
  4. Generate a grounded answer citing document IDs

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab11_graphrag.json")
with open(_data_path, encoding="utf-8") as f:
    _lab11_data = json.load(f)
DOCUMENTS = _lab11_data["documents"]
QUERIES = _lab11_data["queries"]

FRAMEWORK = "langgraph"

EXTRACT_PROMPT = _load_prompt("lab11_extract_entities", """You are an entity extraction system. Given a document, extract the key entities and their relationships.

Entity types: Person, Technology, Concept, Organization, Framework, Language, Pattern

Respond with ONLY a JSON array:
[{"entity": "name", "type": "type", "relationships": [{"target": "other", "relation": "relation_type"}]}]""")

GENERATE_PROMPT = _load_prompt("lab11_generate_answer", """You are a research assistant. Using ONLY the provided context documents retrieved via knowledge graph traversal, answer the user's question.

Rules:
- Ground your answer entirely in the provided context. Do not add information from prior knowledge.
- Cite document IDs in square brackets, e.g., [doc01], [doc02].
- If the context does not contain enough information, say so explicitly.
- Be concise but thorough.""")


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


# ── Graph state ──────────────────────────────────────────────────────────

class GraphRAGState(TypedDict):
    query: str
    query_entities: list
    graph_doc_ids: list
    traversed_entities: list
    context: str
    answer: str
    hops: int


@observe(name="extract-query-entities")
def extract_query_entities_node(state: GraphRAGState) -> dict:
    messages = [
        {"role": "system", "content": "Extract key entities from this query for knowledge graph lookup. Output ONLY a JSON array of strings."},
        {"role": "user", "content": state["query"]},
    ]
    content = traced_llm_call(messages, temperature=0.1)
    entities = []
    try:
        m = re.search(r'\[[\s\S]*?\]', content)
        if m:
            entities = json.loads(m.group())
    except (json.JSONDecodeError, TypeError):
        entities = [w for w in state["query"].split() if len(w) > 3]
    langfuse.update_current_span(input=state["query"], output={"entities": entities})
    return {"query_entities": entities}


@observe(name="graph-traverse", as_type="retriever")
def graph_traverse_node(state: GraphRAGState) -> dict:
    all_doc_ids, all_traversed = set(), set()
    for entity in state["query_entities"]:
        for match in KNOWLEDGE_GRAPH.find_entity(entity):
            dids, visited = KNOWLEDGE_GRAPH.traverse(match["name"], max_hops=2)
            all_doc_ids.update(dids)
            all_traversed.update(visited)
    if not all_doc_ids:
        query_terms = set(state["query"].lower().split())
        for doc in DOCUMENTS:
            if sum(1 for t in query_terms if len(t) > 2 and t in doc["content"].lower()) > 0:
                all_doc_ids.add(doc["id"])
    doc_map = {d["id"]: d for d in DOCUMENTS}
    docs = [doc_map[did] for did in all_doc_ids if did in doc_map]
    context = "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)
    langfuse.update_current_span(output={"doc_ids": list(all_doc_ids), "traversed": list(all_traversed), "doc_count": len(docs)})
    return {"graph_doc_ids": list(all_doc_ids), "traversed_entities": list(all_traversed), "context": context, "hops": 2}


@observe(name="generate-answer")
def generate_node(state: GraphRAGState) -> dict:
    messages = [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Context:\n{state['context']}\n\nQuestion: {state['query']}"},
    ]
    answer = traced_llm_call(messages)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


graph = StateGraph(GraphRAGState)
graph.add_node("extract_entities", extract_query_entities_node)
graph.add_node("traverse", graph_traverse_node)
graph.add_node("generate", generate_node)
graph.add_edge(START, "extract_entities")
graph.add_edge("extract_entities", "traverse")
graph.add_edge("traverse", "generate")
graph.add_edge("generate", END)
graphrag_agent = graph.compile()


@observe(name="graphrag-agent", as_type="agent")
def run_graphrag(query_data: dict) -> dict:
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])
    langfuse.update_current_span(input=query, metadata={"pattern": "graphrag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")})

    t0 = time.perf_counter()
    result = graphrag_agent.invoke({
        "query": query, "query_entities": [], "graph_doc_ids": [],
        "traversed_entities": [], "context": "", "answer": "", "hops": 0,
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    doc_ids = result.get("graph_doc_ids", [])
    traversed = result.get("traversed_entities", [])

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
            t0 = time.perf_counter()
            result = run_graphrag(qd)
            print(f"  [graphrag] {time.perf_counter() - t0:.2f}s")
        print(f"  Graph docs: {result['doc_ids']}")
        print(f"  Entities traversed: {len(result['traversed_entities'])} | Coverage: {result['entity_coverage']:.2f}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Answer] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
