"""
Lab 11 - GraphRAG (Google ADK)

Graph-based Retrieval-Augmented Generation:
  1. Build a knowledge graph from documents via LLM entity extraction.
  2. ADK LlmAgent uses tools to query entities and traverse the graph.
  3. Collect connected documents via graph traversal.
  4. Agent generates a grounded answer citing document IDs.
"""

import sys, os, json, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab11_data = load_user_inputs("lab11_graphrag.json")
DOCUMENTS = _lab11_data["documents"]
QUERIES = _lab11_data["queries"]
FRAMEWORK = "google-adk"

EXTRACT_PROMPT = load_prompt("lab11_extract_entities.txt")


class KnowledgeGraph:
    def __init__(self):
        self.entities = {}
        self.edges = []
        self.communities = {}

    def add_entity(self, name, entity_type, doc_id):
        key = name.lower()
        self.entities.setdefault(key, {"name": name, "type": entity_type, "doc_ids": set()})
        self.entities[key]["doc_ids"].add(doc_id)

    def add_edge(self, source, relation, target, doc_id):
        self.edges.append((source.lower(), relation, target.lower(), doc_id))

    def find_entity(self, name):
        key = name.lower()
        if key in self.entities:
            return [self.entities[key]]
        return [e for k, e in self.entities.items() if key in k or k in key]

    def traverse(self, entity_name, max_hops=2):
        start = entity_name.lower()
        visited, doc_ids = set(), set()
        queue = [(start, 0)]
        while queue:
            cur, d = queue.pop(0)
            if cur in visited or d > max_hops:
                continue
            visited.add(cur)
            if cur in self.entities:
                doc_ids.update(self.entities[cur]["doc_ids"])
            for src, _, tgt, did in self.edges:
                if src == cur and tgt not in visited:
                    doc_ids.add(did); queue.append((tgt, d + 1))
                elif tgt == cur and src not in visited:
                    doc_ids.add(did); queue.append((src, d + 1))
        return doc_ids, visited

    def detect_communities(self):
        visited = set(); cid = 0
        self.communities = {}
        for k in self.entities:
            if k not in visited:
                comp = set(); queue = [k]
                while queue:
                    n = queue.pop(0)
                    if n in comp:
                        continue
                    comp.add(n)
                    for src, _, tgt, _ in self.edges:
                        if src == n and tgt not in comp:
                            queue.append(tgt)
                        elif tgt == n and src not in comp:
                            queue.append(src)
                visited.update(comp)
                self.communities[cid] = list(comp); cid += 1


@observe(name="build-knowledge-graph")
def build_knowledge_graph(documents) -> KnowledgeGraph:
    kg = KnowledgeGraph()
    for doc in documents:
        content = traced_llm_call(
            [{"role": "system", "content": EXTRACT_PROMPT},
             {"role": "user", "content": f"Document [{doc['id']}] {doc['title']}:\n{doc['content']}"}],
            temperature=0.1,
        )
        try:
            m = re.search(r'\[[\s\S]*\]', content)
            if m:
                for ent in json.loads(m.group()):
                    name = ent.get("entity", "")
                    if not name:
                        continue
                    kg.add_entity(name, ent.get("type", "Concept"), doc["id"])
                    for rel in ent.get("relationships", []):
                        target = rel.get("target", "")
                        if target:
                            kg.add_entity(target, "Concept", doc["id"])
                            kg.add_edge(name, rel.get("relation", "related_to"), target, doc["id"])
        except (json.JSONDecodeError, TypeError):
            pass
    kg.detect_communities()
    langfuse.update_current_span(output={
        "entity_count": len(kg.entities), "edge_count": len(kg.edges),
        "community_count": len(kg.communities),
    })
    return kg


_last_traversal_info: dict = {}
KNOWLEDGE_GRAPH = KnowledgeGraph()


def query_knowledge_graph(entity: str) -> str:
    """Look up an entity in the knowledge graph and traverse up to 2 hops to find connected documents.

    Args:
        entity: The entity name to look up.

    Returns:
        Connected documents found via traversal.
    """
    global _last_traversal_info
    matches = KNOWLEDGE_GRAPH.find_entity(entity)
    if not matches:
        return f"Entity '{entity}' not found in knowledge graph."
    all_doc_ids = set(); all_visited = set()
    for m in matches:
        dids, vis = KNOWLEDGE_GRAPH.traverse(m["name"], max_hops=2)
        all_doc_ids.update(dids); all_visited.update(vis)
    doc_map = {d["id"]: d for d in DOCUMENTS}
    docs = [doc_map[did] for did in all_doc_ids if did in doc_map]
    _last_traversal_info.setdefault("doc_ids", set()).update(all_doc_ids)
    _last_traversal_info.setdefault("traversed", set()).update(all_visited)
    if not docs:
        return f"Entity '{entity}' found but no connected documents."
    return f"Graph traversal from '{entity}' ({len(all_visited)} entities):\n\n" + \
        "\n\n".join(f"[{d['id']}] {d['title']}: {d['content']}" for d in docs)


def list_graph_communities() -> str:
    """List entity communities in the knowledge graph."""
    parts = []
    for cid, members in KNOWLEDGE_GRAPH.communities.items():
        names = [KNOWLEDGE_GRAPH.entities.get(m, {}).get("name", m) for m in members[:8]]
        parts.append(f"Community {cid}: {', '.join(names)}")
    return "\n".join(parts) if parts else "No communities detected."


model = get_adk_model()
agent = LlmAgent(
    name="graphrag_agent",
    model=model,
    instruction=load_prompt("lab11_graphrag_system.txt"),
    tools=[query_knowledge_graph, list_graph_communities],
)


@observe(name="graphrag-agent", as_type="agent")
def run_graphrag(query_data: dict) -> dict:
    global _last_traversal_info
    _last_traversal_info = {}
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "graphrag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    prompt = (f"Answer this question by querying the knowledge graph for relevant entities and "
              f"traversing their connections. Cite document IDs. Ground answer only in retrieved docs.\n\n"
              f"Question: {query}")
    answer = run_adk_agent_sync(agent, prompt, app_name="lab11-graphrag")

    doc_ids = list(_last_traversal_info.get("doc_ids", set()))
    traversed = list(_last_traversal_info.get("traversed", set()))

    coverage = (sum(1 for eid in expected_ids if eid in doc_ids) / len(expected_ids)) if expected_ids else 1.0
    score_trace("entity-coverage", coverage)
    score_trace("graph-depth", float(len(traversed)))
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={"doc_ids": doc_ids, "traversed_count": len(traversed)})
    return {"answer": answer, "entity_coverage": coverage, "traversed_entities": traversed,
            "doc_ids": doc_ids, "grounded": grounded}


if __name__ == "__main__":
    print_header(11, "GraphRAG", FRAMEWORK)

    print("\n  Building knowledge graph...")
    with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK, "build-graph"], metadata={"pattern": "graphrag"}):
        with Timer("build-graph"):
            KNOWLEDGE_GRAPH = build_knowledge_graph(DOCUMENTS)
    print(f"  Graph: {len(KNOWLEDGE_GRAPH.entities)} entities, "
          f"{len(KNOWLEDGE_GRAPH.edges)} edges, {len(KNOWLEDGE_GRAPH.communities)} communities")

    for i, qd in enumerate(QUERIES, 1):
        print(f"\n{'─' * 60}\n  Query {i}/{len(QUERIES)} [{qd.get('difficulty', '?')}]\n  Input: {qd['query']}")
        with propagate_attributes(tags=["lab-11", "graphrag", FRAMEWORK], metadata={"pattern": "graphrag"}):
            with Timer("graphrag"):
                r = run_graphrag(qd)
        print(f"  Graph docs: {r['doc_ids']}")
        print(f"  Entities traversed: {len(r['traversed_entities'])} | Coverage: {r['entity_coverage']:.2f}")
        print_result("Answer", r["answer"])
        print(f"  Grounded: {r['grounded']}")

    print_footer()
