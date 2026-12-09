"""Runs a template against Neo4j and returns rows (and the subgraph when the template has one)."""
import re

from neo4j import GraphDatabase

from config import load_secrets
from templates import TEMPLATES

LABEL_NAME = {
    "Driver": lambda p: f"{p.get('forename', '')} {p.get('surname', '')}",
    "Constructor": lambda p: p.get("constructor_name"),
    "Circuit": lambda p: p.get("circuit_name"),
    "Race": lambda p: f"{p.get('year')} {p.get('name')}",
    "Season": lambda p: str(p.get("year")),
    "Status": lambda p: p.get("status"),
    "Result": lambda p: f"Result P{p.get('positionOrder')}",
    "Qualifying": lambda p: f"Qualifying P{p.get('position')}",
    "PitStop": lambda p: f"Stop {p.get('stop')} lap {p.get('lap')}",
}


class KnowledgeGraph:
    def __init__(self):
        s = load_secrets()
        self.driver = GraphDatabase.driver(s["NEO4J_URI"], auth=(s["NEO4J_USERNAME"], s["NEO4J_PASSWORD"]),
                                           notifications_min_severity="OFF")
        self.database = s.get("NEO4J_DATABASE")

    def _session(self):
        return self.driver.session(**({"database": self.database} if self.database else {}))

    @staticmethod
    def used_parameters(cypher, params):
        return {k: v for k, v in params.items() if re.search(rf"\${k}\b", cypher)}

    def run(self, name, params):
        """Return (rows, parameters used, subgraph or None). An empty list means: no data."""
        t = TEMPLATES[name]
        used = self.used_parameters(t["cypher"], params)
        with self._session() as session:
            rows = [r.data() for r in session.run(t["cypher"], used)]
        # an aggregation over nothing returns one row of zeros / nulls: that is "no data"
        if len(rows) == 1 and all(v in (None, 0, []) for v in rows[0].values()):
            rows = []
        subgraph = None
        if rows and t["graph"]:
            with self._session() as session:
                result = session.run(t["graph"], self.used_parameters(t["graph"], params)).graph()
                nodes = {}
                for n in result.nodes:
                    label = next(iter(n.labels))
                    nodes[n.element_id] = {"id": n.element_id, "label": label, "name": LABEL_NAME[label](dict(n))}
                edges = [{"source": r.start_node.element_id, "type": r.type, "target": r.end_node.element_id}
                         for r in result.relationships]
            subgraph = {"nodes": list(nodes.values()), "edges": edges}
        return rows, used, subgraph
