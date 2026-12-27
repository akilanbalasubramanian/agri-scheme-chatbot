"""
Dual-Backend Knowledge Graph RAG Store (NetworkX default | Neo4j optional).
Extracts Agri Scheme triples via OpenAI Structured Output and supports
multi-hop subgraph retrieval + JSON subgraph export for Streamlit visualization.
"""
import os
import certifi
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import networkx as nx
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

os.environ["SSL_CERT_FILE"] = certifi.where()
try:
    from config import settings
except ImportError:
    from config import settings

# --- Agriculture Domain Ontology for Structured Extraction ---
NodeType = Literal[
    "Scheme",
    "Component",
    "SubsidyOrBenefit",
    "Eligibility",
    "ContactOfficer",
    "Department",
    "Crop",
    "Document",
    "Location",
]


class KGTriple(BaseModel):
    source: str = Field(..., description="Canonical name of source entity")
    source_type: NodeType = Field(..., description="Entity category of source")
    relation: str = Field(
        ...,
        description=(
            "UPPER_SNAKE_CASE verb e.g. PROVIDES_SUBSIDY, HAS_ELIGIBILITY, "
            "CONTACT_OFFICER, COVERS_CROP, IMPLEMENTED_BY, REQUIRES_DOCUMENT"
        ),
    )
    target: str = Field(..., description="Canonical name of target entity")
    target_type: NodeType = Field(..., description="Entity category of target")


class ExtractedTriples(BaseModel):
    triples: List[KGTriple] = Field(default_factory=list)


class QueryEntities(BaseModel):
    entities: List[str] = Field(
        default_factory=list,
        description=(
            "Key scheme names, crops, subsidy terms, or officer titles "
            "mentioned or implied in the user query"
        ),
    )


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an expert Agricultural Knowledge Graph engineer. "
                "Extract concise, factual triples from Tamil Nadu paddy agricultural scheme text. "
                "Focus on scheme names, components, exact subsidy percentages/amounts, "
                "eligibility conditions, required documents, target crops, implementing departments, "
                "and officers to be contacted. Avoid vague or duplicate triples."
            ),
        ),
        ("human", "Extract knowledge graph triples from this chunk:\n\n{text}"),
    ]
)

QUERY_ENTITY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "Extract 1 to 6 key agricultural scheme terms, crop names, subsidy items, "
                "eligibility criteria, or officer designations from the user question "
                "to search a Knowledge Graph."
            ),
        ),
        ("human", "{question}"),
    ]
)


def _sanitize_rel(rel: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", rel.strip().upper()).strip("_")
    return cleaned or "RELATED_TO"


class BaseKGStore:
    def __init__(self) -> None:
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=0
        )
        self.extractor_chain = EXTRACTION_PROMPT | self.llm.with_structured_output(
            ExtractedTriples
        )
        self.query_entity_chain = QUERY_ENTITY_PROMPT | self.llm.with_structured_output(
            QueryEntities
        )

    def extract_triples_from_docs(self, docs: List[Document]) -> List[Dict[str, str]]:
        all_triples: List[Dict[str, str]] = []
        seen = set()

        for idx, doc in enumerate(docs):
            try:
                result: ExtractedTriples = self.extractor_chain.invoke(
                    {"text": doc.page_content}
                )
            except Exception as exc:
                print(f"[KG WARN] Extraction skipped for chunk {idx}: {exc}")
                continue

            section = doc.metadata.get("section", "General")
            for t in result.triples:
                src = t.source.strip()
                tgt = t.target.strip()
                rel = _sanitize_rel(t.relation)
                if not src or not tgt or src.lower() == tgt.lower():
                    continue
                sig = (src.lower(), rel, tgt.lower())
                if sig in seen:
                    continue
                seen.add(sig)
                all_triples.append(
                    {
                        "source": src,
                        "source_type": t.source_type,
                        "relation": rel,
                        "target": tgt,
                        "target_type": t.target_type,
                        "section": section,
                    }
                )
        return all_triples

    def extract_query_terms(self, question: str) -> List[str]:
        try:
            res: QueryEntities = self.query_entity_chain.invoke({"question": question})
            terms = [e.strip().lower() for e in res.entities if e.strip()]
        except Exception:
            terms = []
        tokens = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]+", question)
            if len(w) >= 4
        ]
        return list(dict.fromkeys(terms + tokens))


# =============================================================================
# 1. NetworkX Implementation (Zero External Infrastructure - Local JSON)
# =============================================================================
class NetworkXKGStore(BaseKGStore):
    def __init__(self, graph_path: Path = settings.nx_graph_path) -> None:
        super().__init__()
        self.graph_path = graph_path
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

    def build_and_save(self, docs: List[Document]) -> Dict[str, int]:
        triples = self.extract_triples_from_docs(docs)
        self.graph = nx.MultiDiGraph()

        for t in triples:
            self.graph.add_node(t["source"], entity_type=t["source_type"])
            self.graph.add_node(t["target"], entity_type=t["target_type"])
            self.graph.add_edge(
                t["source"],
                t["target"],
                relation=t["relation"],
                section=t["section"],
            )

        data = nx.node_link_data(self.graph)
        self.graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return self.stats()

    def load(self) -> bool:
        if not self.graph_path.exists():
            return False
        data = json.loads(self.graph_path.read_text(encoding="utf-8"))
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True)
        return self.graph.number_of_nodes() > 0

    def stats(self) -> Dict[str, int]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
        }

    def query(
        self, question: str, max_hops: int = 2, max_facts: int = 20
    ) -> Tuple[List[str], Dict[str, Any]]:
        if self.graph.number_of_nodes() == 0:
            self.load()
        if self.graph.number_of_nodes() == 0:
            return [], {"nodes": [], "edges": []}

        terms = self.extract_query_terms(question)

        scored_nodes: List[Tuple[int, str]] = []
        for node in self.graph.nodes():
            node_l = str(node).lower()
            score = sum(3 if term in node_l or node_l in term else 0 for term in terms)
            if score > 0:
                scored_nodes.append((score, node))

        scored_nodes.sort(key=lambda x: x[0], reverse=True)
        seed_nodes = [n for _, n in scored_nodes[:6]]

        if not seed_nodes:
            return [], {"nodes": [], "edges": []}

        undirected = self.graph.to_undirected()
        visited_nodes = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(max_hops):
            next_frontier = set()
            for node in frontier:
                for nbr in undirected.neighbors(node):
                    if nbr not in visited_nodes:
                        next_frontier.add(nbr)
            visited_nodes.update(next_frontier)
            frontier = next_frontier
            if len(visited_nodes) >= 35:
                break

        facts: List[str] = []
        sub_edges: List[Dict[str, str]] = []
        sub_nodes_map: Dict[str, str] = {}

        for u, v, data in self.graph.edges(visited_nodes, data=True):
            if u in visited_nodes and v in visited_nodes:
                rel = data.get("relation", "RELATED_TO")
                u_type = self.graph.nodes[u].get("entity_type", "Entity")
                v_type = self.graph.nodes[v].get("entity_type", "Entity")
                fact = f"({u} [{u_type}]) --[{rel}]--> ({v} [{v_type}])"
                if fact not in facts:
                    facts.append(fact)
                    sub_edges.append({"source": u, "target": v, "relation": rel})
                    sub_nodes_map[u] = u_type
                    sub_nodes_map[v] = v_type
                if len(facts) >= max_facts:
                    break

        subgraph = {
            "nodes": [{"id": n, "type": t} for n, t in sub_nodes_map.items()],
            "edges": sub_edges,
        }
        return facts, subgraph

    def sample_subgraph(self, limit: int = 40) -> Dict[str, Any]:
        if self.graph.number_of_nodes() == 0:
            self.load()
        edges = []
        nodes_map: Dict[str, str] = {}
        for u, v, data in list(self.graph.edges(data=True))[:limit]:
            edges.append(
                {"source": u, "target": v, "relation": data.get("relation", "RELATED_TO")}
            )
            nodes_map[u] = self.graph.nodes[u].get("entity_type", "Entity")
            nodes_map[v] = self.graph.nodes[v].get("entity_type", "Entity")
        return {
            "nodes": [{"id": n, "type": t} for n, t in nodes_map.items()],
            "edges": edges,
        }


# =============================================================================
# 2. Neo4j Implementation (via langchain-neo4j)
# =============================================================================
class Neo4jKGStore(BaseKGStore):
    def __init__(self) -> None:
        super().__init__()
        from langchain_neo4j import Neo4jGraph

        self.neo4j = Neo4jGraph(
            url=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
        )

    def build_and_save(self, docs: List[Document]) -> Dict[str, int]:
        triples = self.extract_triples_from_docs(docs)
        self.neo4j.query("MATCH (n:AgriEntity) DETACH DELETE n")

        for t in triples:
            rel = _sanitize_rel(t["relation"])
            cypher = f"""
            MERGE (s:AgriEntity {{name: $source}})
            SET s.entity_type = $source_type
            MERGE (o:AgriEntity {{name: $target}})
            SET o.entity_type = $target_type
            MERGE (s)-[r:{rel}]->(o)
            SET r.section = $section
            """
            self.neo4j.query(
                cypher,
                params={
                    "source": t["source"],
                    "source_type": t["source_type"],
                    "target": t["target"],
                    "target_type": t["target_type"],
                    "section": t["section"],
                },
            )
        self.neo4j.refresh_schema()
        return self.stats()

    def load(self) -> bool:
        return self.stats()["nodes"] > 0

    def stats(self) -> Dict[str, int]:
        n_res = self.neo4j.query("MATCH (n:AgriEntity) RETURN count(n) AS c")
        e_res = self.neo4j.query(
            "MATCH (:AgriEntity)-[r]->(:AgriEntity) RETURN count(r) AS c"
        )
        return {
            "nodes": int(n_res[0]["c"]) if n_res else 0,
            "edges": int(e_res[0]["c"]) if e_res else 0,
        }

    def query(
        self, question: str, max_hops: int = 2, max_facts: int = 20
    ) -> Tuple[List[str], Dict[str, Any]]:
        terms = self.extract_query_terms(question)
        if not terms:
            return [], {"nodes": [], "edges": []}

        hops = max(1, min(int(max_hops), 2))
        cypher = f"""
        MATCH (n:AgriEntity)
        WHERE any(term IN $terms WHERE toLower(n.name) CONTAINS term)
        WITH collect(n)[0..6] AS seeds
        UNWIND seeds AS seed
        MATCH path = (seed)-[*1..{hops}]-(nbr:AgriEntity)
        UNWIND relationships(path) AS r
        WITH DISTINCT startNode(r) AS s, r, endNode(r) AS o
        RETURN s.name AS source, s.entity_type AS source_type,
            type(r) AS relation, o.name AS target, o.entity_type AS target_type
        LIMIT $limit
        """
        rows = self.neo4j.query(cypher, params={"terms": terms, "limit": max_facts})

        facts: List[str] = []
        sub_edges: List[Dict[str, str]] = []
        sub_nodes_map: Dict[str, str] = {}

        for row in rows:
            u, u_t = row["source"], row.get("source_type", "Entity")
            v, v_t = row["target"], row.get("target_type", "Entity")
            rel = row["relation"]
            fact = f"({u} [{u_t}]) --[{rel}]--> ({v} [{v_t}])"
            if fact not in facts:
                facts.append(fact)
                sub_edges.append({"source": u, "target": v, "relation": rel})
                sub_nodes_map[u] = u_t
                sub_nodes_map[v] = v_t

        return facts, {
            "nodes": [{"id": n, "type": t} for n, t in sub_nodes_map.items()],
            "edges": sub_edges,
        }

    def sample_subgraph(self, limit: int = 40) -> Dict[str, Any]:
        rows = self.neo4j.query(
            """
            MATCH (s:AgriEntity)-[r]->(o:AgriEntity)
            RETURN s.name AS source, s.entity_type AS source_type,
            type(r) AS relation, o.name AS target, o.entity_type AS target_type
            LIMIT $limit
            """,
            params={"limit": limit},
        )
        edges = []
        nodes_map: Dict[str, str] = {}
        for row in rows:
            edges.append(
                {
                    "source": row["source"],
                    "target": row["target"],
                    "relation": row["relation"],
                }
            )
            nodes_map[row["source"]] = row.get("source_type", "Entity")
            nodes_map[row["target"]] = row.get("target_type", "Entity")
        return {
            "nodes": [{"id": n, "type": t} for n, t in nodes_map.items()],
            "edges": edges,
        }


def create_kg_store() -> BaseKGStore:
    if settings.kg_backend == "neo4j":
        return Neo4jKGStore()
    return NetworkXKGStore()