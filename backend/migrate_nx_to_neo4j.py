"""
Migrate existing NetworkX graph (storage/kg_graph.json) directly into Neo4j
with zero OpenAI re-extraction cost, then verify counts and live Cypher queries.
"""

import json
import re
import sys
from pathlib import Path
import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
for _p in (str(BACKEND_DIR), str(ROOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx as nx
from langchain_neo4j import Neo4jGraph

from config import settings


def sanitize_rel(rel: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel).strip().upper()).strip("_")
    return cleaned or "RELATED_TO"


def sanitize_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "", str(label).strip())
    return cleaned or "Entity"


def migrate() -> None:
    if not settings.nx_graph_path.exists():
        raise FileNotFoundError(
            f"NetworkX graph not found at {settings.nx_graph_path}. Build NetworkX KG first."
        )

    print(f"[1/4] Loading NetworkX graph from {settings.nx_graph_path} ...")
    raw = json.loads(settings.nx_graph_path.read_text(encoding="utf-8"))
    nx_graph = nx.node_link_graph(raw, directed=True, multigraph=True)
    nx_nodes = nx_graph.number_of_nodes()
    nx_edges = nx_graph.number_of_edges()
    print(f"      NetworkX totals: {nx_nodes} nodes, {nx_edges} edges")

    print(f"[2/4] Connecting to Neo4j at {settings.neo4j_uri} ...")
    graph = Neo4jGraph(
        url=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        refresh_schema=False,
    )

    # Clear old AgriEntity nodes & ensure fast lookup index on name
    graph.query("MATCH (n:AgriEntity) DETACH DELETE n")
    graph.query(
        "CREATE INDEX agri_entity_name_idx IF NOT EXISTS FOR (n:AgriEntity) ON (n.name)"
    )

    # Batch-create all nodes with both :AgriEntity and their ontology label (e.g., :Scheme)
    print("[3/4] Uploading nodes and relationships to Neo4j ...")
    nodes_by_type = {}
    for node_id, attrs in nx_graph.nodes(data=True):
        etype = sanitize_label(attrs.get("entity_type", "Entity"))
        nodes_by_type.setdefault(etype, []).append(
            {"name": str(node_id), "entity_type": etype}
        )

    for etype, rows in nodes_by_type.items():
        cypher = f"""
        UNWIND $rows AS row
        MERGE (n:AgriEntity {{name: row.name}})
        SET n.entity_type = row.entity_type, n:{etype}
        """
        graph.query(cypher, params={"rows": rows})

    # Batch-create edges grouped by relationship type
    edges_by_rel = {}
    for u, v, data in nx_graph.edges(data=True):
        rel = sanitize_rel(data.get("relation", "RELATED_TO"))
        edges_by_rel.setdefault(rel, []).append(
            {
                "source": str(u),
                "target": str(v),
                "section": str(data.get("section", "General")),
            }
        )

    for rel, rows in edges_by_rel.items():
        cypher = f"""
        UNWIND $rows AS row
        MATCH (s:AgriEntity {{name: row.source}})
        MATCH (o:AgriEntity {{name: row.target}})
        MERGE (s)-[r:{rel}]->(o)
        SET r.section = row.section
        """
        graph.query(cypher, params={"rows": rows})

    graph.refresh_schema()

    # Verification
    print("[4/4] Verifying Neo4j graph counts & sample Cypher queries ...")
    n_count = graph.query("MATCH (n:AgriEntity) RETURN count(n) AS c")[0]["c"]
    e_count = graph.query("MATCH (:AgriEntity)-[r]->(:AgriEntity) RETURN count(r) AS c")[0]["c"]
    print(f"      Neo4j totals   : {n_count} nodes, {e_count} edges")

    top_schemes = graph.query(
        """
        MATCH (s:Scheme)-[r]->(o:AgriEntity)
        RETURN s.name AS scheme, count(r) AS connections
        ORDER BY connections DESC
        LIMIT 5
        """
    )
    print("\nTop 5 Connected Schemes in Neo4j:")
    for row in top_schemes:
        print(f"  - {row['scheme']} ({row['connections']} relationships)")

    sample_officers = graph.query(
        """
        MATCH (s:AgriEntity)-[r]->(o:ContactOfficer)
        RETURN s.name AS scheme, type(r) AS rel, o.name AS officer
        LIMIT 5
        """
    )
    print("\nSample Contact Officer Triples in Neo4j:")
    for row in sample_officers:
        print(f"  - ({row['scheme']}) --[{row['rel']}]--> ({row['officer']})")

    graph.close()
    print("\n[SUCCESS] Neo4j migration and verification complete!")


if __name__ == "__main__":
    migrate()