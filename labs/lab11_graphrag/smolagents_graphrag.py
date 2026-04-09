"""
Lab 11 - GraphRAG (smolagents)

Graph-based Retrieval-Augmented Generation:
  1. Build a knowledge graph from documents (entity extraction)
  2. Agent uses tools to query entities and traverse the graph
  3. Collect connected documents via graph traversal
  4. Generate a grounded answer citing document IDs

Uses smolagents ToolCallingAgent with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_smolagents_model,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs

_lab11_data = load_user_inputs("lab11_graphrag.json")
DOCUMENTS = _lab11_data["documents"]
QUERIES = _lab11_data["queries"]
FRAMEWORK = "smolagents"

SYSTEM_PROMPT = load_prompt("lab11_graphrag_system.txt")
EXTRACT_PROMPT = load_prompt("lab11_extract_entities.txt")
GENERATE_PROMPT = load_prompt("lab11_generate_answer.txt")

sm_model = get_smolagents_model()


# ── Knowledge Graph ──────────────────────────────────────────────────────

class KnowledgeGraph:
    """Simple in-memory knowledge graph: entities → relationships → source docs."""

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
        visited = set()
        doc_ids = set()
        queue = [(start, 0)]
        while queue:
            current, depth = queue.pop(0)
            if current in visited or depth > max_hops:
                continue
            visited.add(current)
            if current in self.entities:
                doc_ids.update(self.entities[current]["doc_ids"])
            for src, rel, tgt, doc_id in self.edges:
                if src == current and tgt not in visited:
                    doc_ids.add(doc_id)
                    queue.append((tgt, depth + 1))
                elif tgt == current and src not in visited:
                    doc_ids.add(doc_id)
                    queue.append((src, depth + 1))
        return doc_ids, visited

    def detect_communities(self):
        visited = set()
        community_id = 0
        self.communities = {}
        for ent_key in self.entities:
            if ent_key not in visited:
                component = set()
                queue = [ent_key]
                while queue:
                    node = queue.pop(0)
                    if node in component:
                        continue
                    component.add(node)
                    for src, _, tgt, _ in self.edges:
                        if src == node and tgt not in component:
                            queue.append(tgt)
                        elif tgt == node and src not in component:
                            queue.append(src)
                visited.update(component)
                self.communities[community_id] = list(component)
                community_id += 1


# ── Build graph at startup ───────────────────────────────────────────────

@observe(name="build-knowledge-graph")
def build_knowledge_graph(documents) -> KnowledgeGraph:
    kg = KnowledgeGraph()
    for doc in documents:
        messages = [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": f"Document [{doc['id']}] {doc['title']}:\n{doc['content']}"},
        ]
        content = traced_llm_call(messages, temperature=0.1)
        try:
            json_match = re.search(r'\[[\s\S]*\]', content)
            if json_match:
                entities = json.loads(json_match.group())
                for ent in entities:
                    name = ent.get("entity", "")
                    etype = ent.get("type", "Concept")
                    if name:
                        kg.add_entity(name, etype, doc["id"])
                        for rel in ent.get("relationships", []):
                            target = rel.get("target", "")
                            relation = rel.get("relation", "related_to")
                            if target:
                                kg.add_entity(target, "Concept", doc["id"])
                                kg.add_edge(name, relation, target, doc["id"])
        except (json.JSONDecodeError, TypeError):
            pass
    kg.detect_communities()
    langfuse.update_current_span(
        output={"entity_count": len(kg.entities), "edge_count": len(kg.edges), "community_count": len(kg.communities)},
    )
    return kg


# ── Graph traversal state ───────────────────────────────────────────────

_last_traversal_info = {}

# Placeholder — set at startup
KNOWLEDGE_GRAPH = KnowledgeGraph()


# ── Tools ────────────────────────────────────────────────────────────────

@tool
def query_knowledge_graph(entity: str) -> str:
    """Look up an entity in the knowledge graph and traverse its connections to find relevant source documents. Returns the connected documents found via graph traversal (up to 2 hops). Call this for each key entity in the user's question.

    Args:
        entity: The entity name to look up in the knowledge graph.

    Returns:
        Connected documents found via graph traversal with IDs, titles, and content.
    """
    global _last_traversal_info

    matches = KNOWLEDGE_GRAPH.find_entity(entity)
    if not matches:
        return f"Entity '{entity}' not found in knowledge graph."

    all_doc_ids = set()
    all_traversed = set()
    for match in matches:
        doc_ids, visited = KNOWLEDGE_GRAPH.traverse(match["name"], max_hops=2)
        all_doc_ids.update(doc_ids)
        all_traversed.update(visited)

    doc_map = {d["id"]: d for d in DOCUMENTS}
    retrieved_docs = [doc_map[did] for did in all_doc_ids if did in doc_map]

    _last_traversal_info.setdefault("doc_ids", set()).update(all_doc_ids)
    _last_traversal_info.setdefault("traversed", set()).update(all_traversed)

    if not retrieved_docs:
        return f"Entity '{entity}' found but no connected documents."

    result_parts = []
    for doc in retrieved_docs:
        result_parts.append(f"[{doc['id']}] {doc['title']}: {doc['content']}")
    return f"Graph traversal from '{entity}' (traversed {len(all_traversed)} entities):\n\n" + "\n\n".join(result_parts)


@tool
def list_graph_communities() -> str:
    """List the communities (clusters of related entities) in the knowledge graph. Useful for understanding the overall structure and finding related topic areas.

    Args:
        No arguments required.

    Returns:
        List of entity communities with their member entities.
    """
    parts = []
    for cid, members in KNOWLEDGE_GRAPH.communities.items():
        names = [KNOWLEDGE_GRAPH.entities.get(m, {}).get("name", m) for m in members[:8]]
        parts.append(f"Community {cid}: {', '.join(names)}")
    return "\n".join(parts) if parts else "No communities detected."


# ── Agent ────────────────────────────────────────────────────────────────

agent = ToolCallingAgent(
    tools=[query_knowledge_graph, list_graph_communities],
    model=sm_model,
    max_steps=10,
)


# ── Tool-call extractor ──────────────────────────────────────────────────

def _get_tools_used(agent_obj) -> dict:
    graph_count = 0
    community_count = 0
    for step in agent_obj.memory.steps:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                if tc.name == "query_knowledge_graph":
                    graph_count += 1
                elif tc.name == "list_graph_communities":
                    community_count += 1
    return {"graph_queries": graph_count, "community_queries": community_count}


# ── Agent entry point ────────────────────────────────────────────────────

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

    t0 = time.perf_counter()
    result = agent.run(
        f"Answer this question by querying the knowledge graph for relevant entities "
        f"and traversing their connections. Cite document IDs in your answer. "
        f"Ground your answer ONLY in retrieved documents.\n\n"
        f"Question: {query}"
    )
    elapsed = time.perf_counter() - t0

    answer = str(result) if result else "(no answer)"
    tool_info = _get_tools_used(agent)
    doc_ids = list(_last_traversal_info.get("doc_ids", set()))
    traversed = list(_last_traversal_info.get("traversed", set()))

    # Score: entity-coverage (NUMERIC)
    if expected_ids:
        coverage = sum(1 for eid in expected_ids if eid in doc_ids) / len(expected_ids)
    else:
        coverage = 1.0
    score_trace(
        "entity-coverage", coverage,
        comment=f"Expected: {expected_ids}, Found via graph: {doc_ids}",
    )

    # Score: graph-depth (NUMERIC)
    score_trace(
        "graph-depth", float(len(traversed)),
        comment=f"Traversed {len(traversed)} entities in knowledge graph",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: doc-count (NUMERIC)
    score_trace(
        "doc-count", float(len(doc_ids)),
        comment=f"Retrieved {len(doc_ids)} documents via graph traversal",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "entity_coverage": coverage,
            "traversed_count": len(traversed),
            "doc_ids": doc_ids,
            "tool_calls": tool_info,
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "entity_coverage": coverage,
        "traversed_entities": traversed,
        "doc_ids": doc_ids,
        "grounded": grounded,
    }


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print_header(11, "GraphRAG", FRAMEWORK)

    print("\n  Building knowledge graph from documents...")
    with propagate_attributes(
        tags=["lab-11", "graphrag", FRAMEWORK, "build-graph"],
        metadata={"pattern": "graphrag"},
    ):
        with Timer("build-graph"):
            KNOWLEDGE_GRAPH = build_knowledge_graph(DOCUMENTS)
    print(f"  Graph: {len(KNOWLEDGE_GRAPH.entities)} entities, {len(KNOWLEDGE_GRAPH.edges)} edges, {len(KNOWLEDGE_GRAPH.communities)} communities")

    for i, query_data in enumerate(QUERIES, 1):
        query = query_data["query"]
        expected_terms = query_data.get("expected_answer_contains", [])
        print(f"\n{'─' * 60}")
        print(f"  Query {i}/{len(QUERIES)} [{query_data.get('difficulty', '?')}]")
        print(f"  Input: {query}")

        with propagate_attributes(
            tags=["lab-11", "graphrag", FRAMEWORK],
            metadata={"pattern": "graphrag"},
        ):
            with Timer("graphrag"):
                result = run_graphrag(query_data)

        print(f"  Graph docs: {result['doc_ids']}")
        print(f"  Entities traversed: {len(result['traversed_entities'])} | Coverage: {result['entity_coverage']:.2f}")
        print_result("Answer", result["answer"])
        if expected_terms:
            found = [t for t in expected_terms if t.lower() in result["answer"].lower()]
            missing = [t for t in expected_terms if t.lower() not in result["answer"].lower()]
            print(f"  Expected terms found: {found}")
            if missing:
                print(f"  Expected terms MISSING: {missing}")
        print(f"  Grounded: {result['grounded']}")

    print_footer()
