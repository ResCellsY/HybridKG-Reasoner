"""Core Knowledge Graph data structures with support for relation metadata,
few-shot / long-tail relation tagging, and fast adjacency lookup."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Entity:
    id: str
    name: str
    entity_type: str
    description: str
    aliases: List[str] = field(default_factory=list)


@dataclass
class RelationMeta:
    name: str
    zh_label: str
    description: str
    inverse_name: str
    is_few_shot: bool = False


@dataclass(frozen=True)
class Triple:
    head: str
    relation: str
    tail: str
    confidence: float = 1.0
    is_distractor: bool = False  # Used only for analysis/evaluation, never leaked to solver


class KnowledgeGraph:
    """Directed labeled multigraph representing a domain Knowledge Graph."""

    def __init__(self) -> None:
        self.entities: Dict[str, Entity] = {}
        self.relations: Dict[str, RelationMeta] = {}
        self.triples: List[Triple] = []
        self._out_edges: Dict[str, List[Triple]] = defaultdict(list)
        self._in_edges: Dict[str, List[Triple]] = defaultdict(list)
        self._rel_triples: Dict[str, List[Triple]] = defaultdict(list)
        self._triple_set: Set[Tuple[str, str, str]] = set()

    def add_entity(self, entity: Entity) -> None:
        self.entities[entity.id] = entity

    def add_relation(self, meta: RelationMeta) -> None:
        self.relations[meta.name] = meta

    def add_triple(
        self,
        head: str,
        relation: str,
        tail: str,
        confidence: float = 1.0,
        is_distractor: bool = False,
    ) -> None:
        if head not in self.entities or tail not in self.entities:
            raise ValueError(f"Unknown entity in triple: ({head}, {relation}, {tail})")
        if relation not in self.relations:
            raise ValueError(f"Unknown relation: {relation}")
        key = (head, relation, tail)
        if key in self._triple_set:
            return
        triple = Triple(head, relation, tail, confidence, is_distractor)
        self._triple_set.add(key)
        self.triples.append(triple)
        self._out_edges[head].append(triple)
        self._in_edges[tail].append(triple)
        self._rel_triples[relation].append(triple)

    def out_edges(self, entity_id: str) -> List[Triple]:
        return self._out_edges.get(entity_id, [])

    def in_edges(self, entity_id: str) -> List[Triple]:
        return self._in_edges.get(entity_id, [])

    def neighbors(self, entity_id: str, include_inverse: bool = True) -> List[Tuple[str, str, float, bool]]:
        """Return list of (relation_label, neighbor_id, confidence, is_inverse)."""
        res: List[Tuple[str, str, float, bool]] = []
        for t in self._out_edges.get(entity_id, []):
            res.append((t.relation, t.tail, t.confidence, False))
        if include_inverse:
            for t in self._in_edges.get(entity_id, []):
                inv_rel = self.relations[t.relation].inverse_name
                res.append((inv_rel, t.head, t.confidence, True))
        return res

    def degree(self, entity_id: str) -> int:
        return len(self._out_edges.get(entity_id, [])) + len(self._in_edges.get(entity_id, []))

    def relation_frequency(self, relation: str) -> int:
        if relation in self._rel_triples:
            return len(self._rel_triples[relation])
        for rname, meta in self.relations.items():
            if meta.inverse_name == relation:
                return len(self._rel_triples[rname])
        return 0

    def is_few_shot_relation(self, relation: str, threshold: int = 8) -> bool:
        if relation in self.relations:
            return self.relations[relation].is_few_shot or self.relation_frequency(relation) <= threshold
        for rname, meta in self.relations.items():
            if meta.inverse_name == relation:
                return meta.is_few_shot or self.relation_frequency(rname) <= threshold
        return False

    def relation_text(self, relation: str) -> str:
        if relation in self.relations:
            m = self.relations[relation]
            return f"{m.name} {m.zh_label} {m.description}"
        for m in self.relations.values():
            if m.inverse_name == relation:
                return f"{m.inverse_name} inverse of {m.name} {m.zh_label} {m.description}"
        return relation

    def entity_text(self, entity_id: str) -> str:
        e = self.entities[entity_id]
        alias_str = " ".join(e.aliases)
        return f"{e.name} {e.entity_type} {alias_str} {e.description}"

    def shortest_hop_distances(self, target_id: str, max_hops: int = 5) -> Dict[str, int]:
        """BFS reverse distance map used for graph topology statistics."""
        from collections import deque

        dist: Dict[str, int] = {target_id: 0}
        q = deque([target_id])
        while q:
            curr = q.popleft()
            d = dist[curr]
            if d >= max_hops:
                continue
            for _, nb, _, _ in self.neighbors(curr, include_inverse=True):
                if nb not in dist:
                    dist[nb] = d + 1
                    q.append(nb)
        return dist

    def stats(self) -> Dict[str, object]:
        few_shot_rels = [r for r, m in self.relations.items() if m.is_few_shot]
        type_counts: Dict[str, int] = defaultdict(int)
        for e in self.entities.values():
            type_counts[e.entity_type] += 1
        return {
            "num_entities": len(self.entities),
            "num_relations": len(self.relations),
            "num_triples": len(self.triples),
            "num_few_shot_relations": len(few_shot_rels),
            "few_shot_relations": few_shot_rels,
            "entity_type_distribution": dict(type_counts),
            "avg_degree": round(
                sum(self.degree(e) for e in self.entities) / max(len(self.entities), 1), 2
            ),
        }

    def export_subgraph(self, center_ids: List[str], hops: int = 1, max_nodes: int = 45) -> Dict[str, object]:
        """Export a JSON-serializable subgraph around given seed entities for visualization."""
        visited: Set[str] = set()
        frontier = list(center_ids)
        for _ in range(hops + 1):
            next_frontier: List[str] = []
            for nid in frontier:
                if nid in visited or nid not in self.entities:
                    continue
                visited.add(nid)
                if len(visited) >= max_nodes:
                    break
                for _, nb, _, _ in self.neighbors(nid, include_inverse=True):
                    if nb not in visited:
                        next_frontier.append(nb)
            frontier = next_frontier
            if len(visited) >= max_nodes:
                break

        nodes = [
            {
                "id": eid,
                "name": self.entities[eid].name,
                "type": self.entities[eid].entity_type,
                "description": self.entities[eid].description,
                "degree": self.degree(eid),
            }
            for eid in visited
        ]
        edges = []
        for t in self.triples:
            if t.head in visited and t.tail in visited:
                edges.append(
                    {
                        "source": t.head,
                        "target": t.tail,
                        "relation": t.relation,
                        "zh_label": self.relations[t.relation].zh_label,
                        "confidence": t.confidence,
                        "is_few_shot": self.relations[t.relation].is_few_shot,
                    }
                )
        return {"nodes": nodes, "edges": edges}
