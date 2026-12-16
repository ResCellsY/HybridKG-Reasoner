"""Automated unit and integration tests for HybridKG-Reasoner."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from backend.app import app
from src.algorithms.pipeline import HybridKGReasoner, ReasonerConfig
from src.kg.benchmark_data import build_ai_science_kg, build_benchmark_questions


class TestHybridKGReasoner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kg = build_ai_science_kg()
        cls.questions = build_benchmark_questions()
        cls.reasoner = HybridKGReasoner(cls.kg, seed=42)
        cls.client = TestClient(app)

    def test_kg_integrity(self) -> None:
        stats = self.kg.stats()
        self.assertGreaterEqual(stats["num_entities"], 70)
        self.assertGreaterEqual(stats["num_relations"], 20)
        self.assertGreaterEqual(stats["num_triples"], 120)
        self.assertGreaterEqual(stats["num_few_shot_relations"], 5)

    def test_all_benchmark_gold_paths_valid(self) -> None:
        for q in self.questions:
            self.assertIn(q.source_entity, self.kg.entities, f"{q.qid} source missing")
            self.assertIn(q.target_entity, self.kg.entities, f"{q.qid} target missing")
            self.assertEqual(q.gold_path[0][0], q.source_entity, f"{q.qid} gold path start mismatch")
            self.assertEqual(q.gold_path[-1][2], q.target_entity, f"{q.qid} gold path end mismatch")
            self.assertEqual(len(q.gold_path), q.num_hops, f"{q.qid} hop count mismatch")
            for h, r, t in q.gold_path:
                nbs = {(rel, nb) for rel, nb, _, _ in self.kg.neighbors(h, include_inverse=True)}
                self.assertIn((r, t), nbs, f"{q.qid} missing KG edge ({h}, {r}, {t})")

    def test_multihop_reasoning_modes(self) -> None:
        q = self.questions[24]  # Q25: 3-hop A* -> Hart & Nilsson -> SRI -> California
        for mode in ("bfs", "astar", "mcts", "hybrid"):
            out = self.reasoner.reason(
                q.question,
                source_entity=q.source_entity,
                config=ReasonerConfig(search_mode=mode),
            )
            self.assertGreater(out.search_result.nodes_expanded, 0)
            self.assertTrue(len(out.verified_answer.ranked_candidates) > 0)

    def test_full_reasoner_accuracy_on_sample(self) -> None:
        # Q41: 4-hop BFS -> Combinatorial Explosion -> A* -> Hart & Nilsson -> SRI
        q = self.questions[40]
        out = self.reasoner.reason(q.question, source_entity=q.source_entity, config=ReasonerConfig())
        top3 = [c.target for c in out.verified_answer.ranked_candidates[:3]]
        self.assertIn(q.target_entity, top3)
        self.assertGreaterEqual(out.verified_answer.faithfulness_score, 0.5)

    def test_fastapi_endpoints(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_qs = self.client.get("/api/questions")
        self.assertEqual(r_qs.status_code, 200)
        self.assertEqual(len(r_qs.json()), 48)

        r_reason = self.client.post(
            "/api/reason",
            json={
                "question": "A* Search 提出者所属的研究机构位于美国哪个地区？",
                "source_entity": "astar",
                "search_mode": "hybrid",
            },
        )
        self.assertEqual(r_reason.status_code, 200)
        body = r_reason.json()
        self.assertIn("answer", body)
        self.assertIn("subgraph", body)

        r_cmp = self.client.post(
            "/api/compare",
            json={"question": "GPT-4 面临的事实幻觉问题可由哪种机制缓解，而该机制又受到哪种对比损失的启发？", "source_entity": "gpt4"},
        )
        self.assertEqual(r_cmp.status_code, 200)
        self.assertEqual(len(r_cmp.json()["comparisons"]), 4)


if __name__ == "__main__":
    unittest.main()
