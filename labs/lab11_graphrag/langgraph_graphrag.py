"""
Lab 11 - GraphRAG (LangGraph)

Graph-based Retrieval-Augmented Generation:
  1. Build a knowledge graph from documents (entity extraction)
  2. Extract entities from user query
  3. Traverse the knowledge graph to find connected documents
  4. Generate a grounded answer citing document IDs

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab11_data = load_user_inputs("lab11_graphrag.json")
DOCUMENTS = _lab11_data["documents"]
QUERIES = _lab11_data["queries"]
FRAMEWORK = "langgraph"

SYSTEM_PROMPT = load_prompt("lab11_graphrag_system.txt")
EXTRACT_PROMPT = load_prompt("lab11_extract_entities.txt")
GENERATE_PROMPT = load_prompt("lab11_generate_answer.txt")


# ── Knowledge Graph ──────────────────────────────────────────────────────

class KnowledgeGraph:
    """Simple in-memory knowledge graph: entities → relationships → source docs."""

    def __init__(self):
        self.entities = {}       # name -> {"type": str, "doc_ids": set}
        self.edges = []          # (source, relation, target, doc_id)
        self.communities = {}    # community_id -> [entity_names]

    def add_entity(self, name, entity_type, doc_id):
        key = name.lower()
        if key not in self.entities:
            self.entities[key] = {"name": name, "type": entity_type, "doc_ids": set()}
        self.entities[key]["doc_ids"].add(doc_id)

    def add_edge(self, source, relation, target, doc_id):
        self.edges.append((source.lower(), relation, target.lower(), doc_id))

    def find_entity(self, name):
        """Fuzzy entity lookup — exact match or substring match."""
        key = name.lower()
        if key in self.entities:
            return [self.entities[key]]
        matches = []
        for ent_key, ent in self.entities.items():
            if key in ent_key or ent_key in key:
                matches.append(ent)
        return matches

    def traverse(self, entity_name, max_hops=2):
        """BFS traversal from an entity, collecting connected doc IDs."""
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
        """Simple connected-component community detection."""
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
    """Extract entities and relationships from each document using the LLM."""
    kg = KnowledgeGraph()

    for doc in documents:
        messages = [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": f"Document [{doc['id']}] {doc['title']}:\n{doc['content']}"},
        ]
        content = traced_llm_call(messages, temperature=0.1)

        # Parse entities from JSON response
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
        output={
            "entity_count": len(kg.entities),
            "edge_count": len(kg.edges),
            "community_count": len(kg.communities),
        },
    )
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


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="extract-query-entities")
def extract_query_entities_node(state: GraphRAGState) -> dict:
    query = state["query"]
    messages = [
        {"role": "system", "content": (
            "Extract the key entities from this query that should be looked up in a knowledge graph. "
            "Output ONLY a JSON array of strings, e.g., [\"Python\", \"Pydantic\", \"type hints\"]. "
            "Focus on specific technologies, concepts, people, and frameworks."
        )},
        {"role": "user", "content": query},
    ]
    content = traced_llm_call(messages, temperature=0.1)

    entities = []
    try:
        json_match = re.search(r'\[[\s\S]*?\]', content)
        if json_match:
            entities = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        entities = [w for w in query.split() if len(w) > 3]

    langfuse.update_current_span(
        input=query, output={"entities": entities},
    )
    return {"query_entities": entities}


@observe(name="graph-traverse", as_type="retriever")
def graph_traverse_node(state: GraphRAGState) -> dict:
    entities = state["query_entities"]
    all_doc_ids = set()
    all_traversed = set()

    for entity in entities:
        matches = KNOWLEDGE_GRAPH.find_entity(entity)
        for match in matches:
            doc_ids, visited = KNOWLEDGE_GRAPH.traverse(match["name"], max_hops=2)
            all_doc_ids.update(doc_ids)
            all_traversed.update(visited)

    # Also add docs from direct BM25 fallback for entities not in graph
    if not all_doc_ids:
        query_terms = set(state["query"].lower().split())
        for doc in DOCUMENTS:
            text = doc["content"].lower()
            score = sum(1 for term in query_terms if len(term) > 2 and term in text)
            if score > 0:
                all_doc_ids.add(doc["id"])

    # Retrieve actual documents
    doc_map = {d["id"]: d for d in DOCUMENTS}
    retrieved_docs = [doc_map[did] for did in all_doc_ids if did in doc_map]

    context = "\n\n".join(
        f"[{doc['id']}] {doc['title']}: {doc['content']}" for doc in retrieved_docs
    )

    langfuse.update_current_span(
        output={
            "doc_ids": list(all_doc_ids),
            "traversed_entities": list(all_traversed),
            "doc_count": len(retrieved_docs),
        },
        metadata={"hops": 2},
    )
    return {
        "graph_doc_ids": list(all_doc_ids),
        "traversed_entities": list(all_traversed),
        "context": context,
        "hops": 2,
    }


@observe(name="generate-answer")
def generate_node(state: GraphRAGState) -> dict:
    query = state["query"]
    context = state["context"]

    messages = [
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    answer = traced_llm_call(messages)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# ── Build graph ──────────────────────────────────────────────────────────

graph = StateGraph(GraphRAGState)
graph.add_node("extract_entities", extract_query_entities_node)
graph.add_node("traverse", graph_traverse_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "extract_entities")
graph.add_edge("extract_entities", "traverse")
graph.add_edge("traverse", "generate")
graph.add_edge("generate", END)

graphrag_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="graphrag-agent", as_type="agent")
def run_graphrag(query_data: dict) -> dict:
    query = query_data["query"]
    expected_ids = query_data.get("expected_doc_ids", [])
    expected_terms = query_data.get("expected_answer_contains", [])

    langfuse.update_current_span(
        input=query,
        metadata={"pattern": "graphrag", "framework": FRAMEWORK, "difficulty": query_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = graphrag_agent.invoke({
        "query": query,
        "query_entities": [],
        "graph_doc_ids": [],
        "traversed_entities": [],
        "context": "",
        "answer": "",
        "hops": 0,
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    doc_ids = result.get("graph_doc_ids", [])
    traversed = result.get("traversed_entities", [])

    # Score: entity-coverage (NUMERIC) — fraction of expected docs found via graph
    if expected_ids:
        coverage = sum(1 for eid in expected_ids if eid in doc_ids) / len(expected_ids)
    else:
        coverage = 1.0
    score_trace(
        "entity-coverage", coverage,
        comment=f"Expected: {expected_ids}, Found via graph: {doc_ids}",
    )

    # Score: graph-depth (NUMERIC) — entities traversed
    score_trace(
        "graph-depth", float(len(traversed)),
        comment=f"Traversed {len(traversed)} entities in knowledge graph",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(term.lower() in answer.lower() for term in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms found: {expected_terms}" if expected_terms else "No expected terms (unanswerable)",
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
