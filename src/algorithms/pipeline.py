"""Unified HybridKG-Reasoner Pipeline.

Combines:
1. Classic Heuristic Search (BFS / A* / MCTS / Hybrid A*+MCTS)
2. Genetic Algorithm (GA) Optimized Search Weights
3. LLM Semantic Guidance
4. Few-Shot Feature Calibration (Tukey + Ledoit-Wolf Shrinkage)
5. Contrastive RAG & Path Faithfulness Verification (Hallucination Suppression)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..kg.graph import KnowledgeGraph
from .contrastive_rag import ContrastiveRAGVerifier, VerifiedAnswer
from .feature_calibration import FewShotFeatureCalibrator
from .search_engines import (
    AStarSearch,
    BFSSearch,
    HybridAStarMCTSSearch,
    MCTSSearch,
    SearchConfig,
    SearchResult,
)
from .semantic_encoder import SemanticGuidanceEncoder


# Default GA-optimized weights (evolved via GeneticWeightOptimizer on AI-SciKG-Bench)
DEFAULT_GA_WEIGHTS = [0.05, 0.15, 1.4, 0.7436, 1.4032, 0.0727, 0.1]
UNOPTIMIZED_MANUAL_WEIGHTS = [0.42, 0.40, 0.45, 0.30, 0.70, 0.04, 0.30]


@dataclass
class ReasonerConfig:
    search_mode: str = "hybrid"  # "bfs" | "astar" | "mcts" | "hybrid"
    use_ga_weights: bool = True
    use_semantic_guidance: bool = True
    use_feature_calibration: bool = True
    use_contrastive_rag: bool = True
    max_hops: int = 4
    max_expansions: int = 110
    mcts_simulations: int = 60
    custom_weights: Optional[List[float]] = None
    seed: int = 42


@dataclass
class ReasoningOutput:
    question: str
    source_entity: str
    config_name: str
    search_result: SearchResult
    verified_answer: VerifiedAnswer
    latency_ms: float
    active_weights: Dict[str, float]


class HybridKGReasoner:
    """End-to-end configurable multi-hop KG reasoning engine."""

    def __init__(self, kg: KnowledgeGraph, seed: int = 42) -> None:
        self.kg = kg
        self.seed = seed
        self.encoder = SemanticGuidanceEncoder(kg, dim=48, seed=seed)
        self.calibrator = FewShotFeatureCalibrator(kg, self.encoder)
        self.verifier = ContrastiveRAGVerifier(kg, self.encoder)

        self._engines = {
            "bfs": BFSSearch(kg, self.encoder, self.calibrator),
            "astar": AStarSearch(kg, self.encoder, self.calibrator),
            "mcts": MCTSSearch(kg, self.encoder, self.calibrator),
            "hybrid": HybridAStarMCTSSearch(kg, self.encoder, self.calibrator),
        }
        self.ga_weights: List[float] = list(DEFAULT_GA_WEIGHTS)

    def set_ga_weights(self, weights: List[float]) -> None:
        self.ga_weights = list(weights)

    def _build_search_config(self, rcfg: ReasonerConfig) -> SearchConfig:
        if rcfg.custom_weights is not None:
            vec = rcfg.custom_weights
        elif rcfg.use_ga_weights:
            vec = self.ga_weights
        else:
            vec = UNOPTIMIZED_MANUAL_WEIGHTS

        scfg = SearchConfig.from_vector(vec)
        scfg.max_hops = rcfg.max_hops
        scfg.max_expansions = rcfg.max_expansions
        scfg.mcts_simulations = rcfg.mcts_simulations
        scfg.use_semantic_guidance = rcfg.use_semantic_guidance
        scfg.use_feature_calibration = rcfg.use_feature_calibration
        scfg.seed = rcfg.seed
        return scfg

    def detect_source_entity(self, question: str) -> Optional[str]:
        """Automatically link the best starting entity mentioned in a free-text question."""
        q_low = question.lower()
        matches: List[tuple[int, str]] = []
        for eid, ent in self.kg.entities.items():
            for cand in [ent.name] + ent.aliases:
                c_low = cand.lower()
                if len(c_low) >= 2 and c_low in q_low:
                    # Prefer earliest appearance and longer name match
                    pos = q_low.find(c_low)
                    matches.append((pos, -len(c_low), eid))
        if matches:
            matches.sort()
            return matches[0][2]
        # Fallback to semantic similarity
        q_vec = self.encoder.encode_text(question)
        best_eid = max(
            self.kg.entities.keys(),
            key=lambda eid: self.encoder.cosine(q_vec, self.encoder.entity_embeddings[eid]),
        )
        return best_eid

    def reason(
        self,
        question: str,
        source_entity: Optional[str] = None,
        config: Optional[ReasonerConfig] = None,
        config_name: str = "HybridKG-Reasoner (Full)",
    ) -> ReasoningOutput:
        rcfg = config or ReasonerConfig()
        src = source_entity or self.detect_source_entity(question)
        if src not in self.kg.entities:
            raise ValueError(f"Source entity not found in KG: {src}")

        scfg = self._build_search_config(rcfg)
        engine = self._engines.get(rcfg.search_mode, self._engines["hybrid"])

        t0 = time.perf_counter()
        s_res = engine.search(question, src, scfg)
        verified = self.verifier.rerank_and_verify(
            question=question,
            candidates=s_res.candidates,
            pruned_distractors=s_res.pruned_distractors,
            lambda_contrast=scfg.lambda_contrast,
            enable_contrastive=rcfg.use_contrastive_rag,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        weight_map = {
            "w_g": round(scfg.w_g, 4),
            "w_h": round(scfg.w_h, 4),
            "w_sem": round(scfg.w_sem, 4),
            "w_cal": round(scfg.w_cal, 4),
            "w_uct": round(scfg.w_uct, 4),
            "w_deg": round(scfg.w_deg, 4),
            "lambda_contrast": round(scfg.lambda_contrast, 4),
        }
        return ReasoningOutput(
            question=question,
            source_entity=src,
            config_name=config_name,
            search_result=s_res,
            verified_answer=verified,
            latency_ms=latency_ms,
            active_weights=weight_map,
        )
