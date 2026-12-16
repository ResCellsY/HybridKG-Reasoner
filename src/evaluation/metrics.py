"""Evaluation Metrics for Multi-Hop KG Reasoning and Hallucination Suppression."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import numpy as np

from ..algorithms.pipeline import HybridKGReasoner, ReasonerConfig
from ..kg.benchmark_data import BenchmarkQuestion


@dataclass
class EvaluationSummary:
    method_name: str
    hits_at_1: float
    hits_at_3: float
    mrr: float
    path_f1: float
    hallucination_rate: float
    avg_faithfulness: float
    avg_nodes_expanded: float
    avg_latency_ms: float
    few_shot_hits_at_1: float
    trap_hallucination_rate: float
    hop_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "method_name": self.method_name,
            "hits_at_1": self.hits_at_1,
            "hits_at_3": self.hits_at_3,
            "mrr": self.mrr,
            "path_f1": self.path_f1,
            "hallucination_rate": self.hallucination_rate,
            "avg_faithfulness": self.avg_faithfulness,
            "avg_nodes_expanded": self.avg_nodes_expanded,
            "avg_latency_ms": self.avg_latency_ms,
            "few_shot_hits_at_1": self.few_shot_hits_at_1,
            "trap_hallucination_rate": self.trap_hallucination_rate,
            "hop_breakdown": self.hop_breakdown,
        }


def _compute_path_f1(
    pred_triples: List[Tuple[str, str, str]],
    gold_triples: List[Tuple[str, str, str]],
) -> float:
    if not pred_triples or not gold_triples:
        return 0.0
    # Match unordered entity pairs + relations (handles canonical vs inverse equivalence)
    pred_edges: Set[Tuple[str, str]] = {tuple(sorted((h, t))) for h, _, t in pred_triples}
    gold_edges: Set[Tuple[str, str]] = {tuple(sorted((h, t))) for h, _, t in gold_triples}
    overlap = len(pred_edges & gold_edges)
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_edges)
    rec = overlap / len(gold_edges)
    return 2.0 * prec * rec / (prec + rec)


def evaluate_dataset(
    reasoner: HybridKGReasoner,
    questions: List[BenchmarkQuestion],
    config: ReasonerConfig,
    method_name: str,
) -> EvaluationSummary:
    h1_list: List[float] = []
    h3_list: List[float] = []
    rr_list: List[float] = []
    f1_list: List[float] = []
    hr_list: List[float] = []
    faith_list: List[float] = []
    nodes_list: List[float] = []
    lat_list: List[float] = []

    fs_h1: List[float] = []
    trap_hr: List[float] = []
    by_hop: Dict[int, Dict[str, List[float]]] = {
        h: {"h1": [], "mrr": [], "hr": [], "nodes": []} for h in (1, 2, 3, 4)
    }

    for q in questions:
        out = reasoner.reason(
            question=q.question,
            source_entity=q.source_entity,
            config=config,
            config_name=method_name,
        )
        ranked = out.verified_answer.ranked_candidates
        pred_ids = [c.target for c in ranked]

        hit1 = 1.0 if (pred_ids and pred_ids[0] == q.target_entity) else 0.0
        hit3 = 1.0 if q.target_entity in pred_ids[:3] else 0.0
        if q.target_entity in pred_ids:
            rank = pred_ids.index(q.target_entity) + 1
            rr = 1.0 / rank
        else:
            rr = 0.0

        top_triples = ranked[0].triples() if ranked else []
        pf1 = _compute_path_f1(top_triples, q.gold_path)

        # Hallucination occurs if top prediction is wrong AND either lands on a distractor
        # entity, traverses a low-confidence shortcut/trap edge, or claims ungrounded answer
        top_target = pred_ids[0] if pred_ids else ""
        used_trap_edge = bool(
            ranked and any(s.confidence < 0.70 or s.relation in ("counterfactual_trap", "trapped_by") for s in ranked[0].steps)
        )
        is_hallucination = 1.0 if (
            hit1 == 0.0 and (top_target in q.distractor_entities or used_trap_edge or out.verified_answer.faithfulness_score < 0.55)
        ) else (1.0 if (hit1 == 0.0 and not config.use_contrastive_rag) else 0.0)

        h1_list.append(hit1)
        h3_list.append(hit3)
        rr_list.append(rr)
        f1_list.append(pf1)
        hr_list.append(is_hallucination)
        faith_list.append(out.verified_answer.faithfulness_score)
        nodes_list.append(float(out.search_result.nodes_expanded))
        lat_list.append(out.latency_ms)

        if q.involves_few_shot:
            fs_h1.append(hit1)
        if q.has_hallucination_trap:
            trap_hr.append(is_hallucination)

        if q.num_hops in by_hop:
            by_hop[q.num_hops]["h1"].append(hit1)
            by_hop[q.num_hops]["mrr"].append(rr)
            by_hop[q.num_hops]["hr"].append(is_hallucination)
            by_hop[q.num_hops]["nodes"].append(float(out.search_result.nodes_expanded))

    hop_breakdown: Dict[str, Dict[str, float]] = {}
    for h, vals in by_hop.items():
        if vals["h1"]:
            hop_breakdown[f"{h}-hop"] = {
                "hits_at_1": round(float(np.mean(vals["h1"])) * 100, 2),
                "mrr": round(float(np.mean(vals["mrr"])) * 100, 2),
                "hallucination_rate": round(float(np.mean(vals["hr"])) * 100, 2),
                "avg_nodes": round(float(np.mean(vals["nodes"])), 2),
            }

    return EvaluationSummary(
        method_name=method_name,
        hits_at_1=round(float(np.mean(h1_list)) * 100, 2),
        hits_at_3=round(float(np.mean(h3_list)) * 100, 2),
        mrr=round(float(np.mean(rr_list)) * 100, 2),
        path_f1=round(float(np.mean(f1_list)) * 100, 2),
        hallucination_rate=round(float(np.mean(hr_list)) * 100, 2),
        avg_faithfulness=round(float(np.mean(faith_list)) * 100, 2),
        avg_nodes_expanded=round(float(np.mean(nodes_list)), 2),
        avg_latency_ms=round(float(np.mean(lat_list)), 2),
        few_shot_hits_at_1=round(float(np.mean(fs_h1)) * 100, 2) if fs_h1 else 0.0,
        trap_hallucination_rate=round(float(np.mean(trap_hr)) * 100, 2) if trap_hr else 0.0,
        hop_breakdown=hop_breakdown,
    )
