"""Contrastive Retrieval-Augmented Generation (Contrastive RAG) & Hallucination Suppression.

Suppresses factual hallucination and spurious shortcut bias by:
1. Constructing hard-negative distractor paths (low-confidence edges, hub shortcuts,
   type-mismatched endpoints, or counterfactual traps) alongside candidate evidence paths.
2. Computing a contrastive margin reranking score:
       S_contrast(p+) = S_pos(q, p+) - lambda * mean_{p- in HardNeg} max(0, margin + S_pos(q, p-) - S_pos(q, p+))
3. Running a deterministic Path Faithfulness Verifier checking KG triple grounding,
   minimum edge confidence, target entity type alignment, and relation-intent coverage.
4. Producing a structured, citation-grounded answer with explicit hallucination risk rating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..kg.graph import KnowledgeGraph
from .search_engines import CandidatePath
from .semantic_encoder import SemanticGuidanceEncoder


@dataclass
class VerifiedAnswer:
    answer_entity_id: str
    answer_entity_name: str
    answer_entity_type: str
    ranked_candidates: List[CandidatePath]
    hard_negatives: List[CandidatePath]
    faithfulness_score: float
    hallucination_risk: str  # "LOW", "MEDIUM", "HIGH"
    is_grounded: bool
    evidence_chain_text: str
    generated_answer: str


class ContrastiveRAGVerifier:
    """Reranks candidate paths via positive-vs-hard-negative contrastive scoring
    and verifies path faithfulness to suppress hallucination."""

    def __init__(self, kg: KnowledgeGraph, encoder: SemanticGuidanceEncoder) -> None:
        self.kg = kg
        self.encoder = encoder

    def _compute_faithfulness(
        self,
        question: str,
        target_types: Dict[str, float],
        rel_intents: Dict[str, float],
        cand: CandidatePath,
    ) -> float:
        if not cand.steps:
            return 0.0

        # 1. Edge confidence grounding (all triples verified in KG)
        min_conf = min(s.confidence for s in cand.steps)
        trap_penalty = 0.55 if any(s.relation in ("counterfactual_trap", "trapped_by") for s in cand.steps) else 0.0

        # 2. Target entity type alignment with question's final clause
        t_ent = self.kg.entities[cand.target]
        t_type = t_ent.entity_type
        if target_types:
            type_score = target_types.get(t_type, 0.0)
        else:
            type_score = 0.65

        # 2b. Bridge-entity check: if the candidate endpoint is already explicitly named
        #     in the question, it is likely an intermediate bridge entity rather than the answer
        q_low = question.lower()
        is_mentioned_bridge = any(
            len(alias) >= 2 and alias.lower() in q_low
            for alias in [t_ent.name] + t_ent.aliases
        )
        bridge_penalty = 0.28 if is_mentioned_bridge else 0.0

        # 3. Relation-intent coverage across hops
        rel_scores = [rel_intents.get(s.relation, 0.15) for s in cand.steps]
        rel_cov = float(np.mean(rel_scores))

        # 4. Calibrated structural coherence
        cal_coh = cand.calibration_avg

        faith = 0.30 * min_conf + 0.38 * type_score + 0.18 * rel_cov + 0.14 * cal_coh - trap_penalty - bridge_penalty
        return float(min(1.0, max(0.0, faith)))

    def rerank_and_verify(
        self,
        question: str,
        candidates: List[CandidatePath],
        pruned_distractors: List[CandidatePath],
        lambda_contrast: float = 0.55,
        enable_contrastive: bool = True,
    ) -> VerifiedAnswer:
        if not candidates:
            return VerifiedAnswer(
                answer_entity_id="",
                answer_entity_name="未检索到可靠实体（拒答以防幻觉）",
                answer_entity_type="Unknown",
                ranked_candidates=[],
                hard_negatives=pruned_distractors,
                faithfulness_score=0.0,
                hallucination_risk="HIGH",
                is_grounded=False,
                evidence_chain_text="无有效知识图谱证据路径",
                generated_answer="在当前知识图谱约束下未发现高置信度多跳证据路径，系统触发保守拒答机制以避免事实幻觉。",
            )

        target_types = self.encoder.infer_target_types(question)
        rel_intents = self.encoder.infer_relation_intents(question)

        # Build hard-negative pool from pruned distractors + low-faithfulness candidates
        hard_negs: List[CandidatePath] = list(pruned_distractors)
        for c in candidates:
            f_score = self._compute_faithfulness(question, target_types, rel_intents, c)
            c.faithfulness = round(f_score, 4)
            if f_score < 0.48 or any(s.confidence < 0.72 for s in c.steps):
                hard_negs.append(c)

        margin = 0.25
        for c in candidates:
            if not enable_contrastive:
                c.contrastive_score = c.raw_score
                continue

            # Contrast positive path against hard negatives
            neg_penalties = []
            for neg in hard_negs:
                if neg.target == c.target:
                    continue
                # Hard negative that shares prefix or high raw score is a dangerous shortcut
                shared_prefix = len(set(c.entities[:-1]) & set(neg.entities[:-1])) > 0
                weight = 1.25 if shared_prefix else 0.75
                hinge = max(0.0, margin + neg.raw_score - c.raw_score)
                neg_penalties.append(weight * hinge)

            contrast_pen = float(np.mean(neg_penalties)) if neg_penalties else 0.0

            # Penalty for low-confidence shortcut edges & type mismatch
            t_ent = self.kg.entities[c.target]
            t_type = t_ent.entity_type
            type_mismatch_pen = 0.45 if (target_types and t_type not in target_types) else 0.0
            q_low = question.lower()
            bridge_pen = 0.42 if any(len(a) >= 2 and a.lower() in q_low for a in [t_ent.name] + t_ent.aliases) else 0.0
            conf_pen = 0.40 * max(0.0, 0.85 - min(s.confidence for s in c.steps))

            c.contrastive_score = round(
                float(c.raw_score + 0.75 * c.faithfulness - lambda_contrast * contrast_pen - type_mismatch_pen - bridge_pen - conf_pen),
                4,
            )

        ranked = sorted(candidates, key=lambda x: x.contrastive_score, reverse=True)
        top = ranked[0]
        ent = self.kg.entities[top.target]

        # Build human-readable grounded evidence chain
        chain_parts = []
        for idx, s in enumerate(top.steps, 1):
            h_name = self.kg.entities[s.head].name
            t_name = self.kg.entities[s.tail].name
            fs_tag = " [小样本关系已校准]" if s.is_few_shot else ""
            chain_parts.append(
                f"第{idx}跳: ({h_name}) --[{s.relation}, conf={s.confidence:.2f}{fs_tag}]--> ({t_name})"
            )
        chain_text = "  ⇒  ".join(chain_parts)

        faith = top.faithfulness
        if faith >= 0.72:
            risk = "LOW"
        elif faith >= 0.50:
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        generated = (
            f"基于知识图谱 {top.num_hops} 跳可验证推理路径，问题答案为【{ent.name}】（实体类型：{ent.entity_type}）。"
            f"简介：{ent.description}。"
            f"经对比式检索增强与路径忠实度核验（忠实度={faith:.2f}，幻觉风险={risk}），"
            f"支撑证据链为：{chain_text}。"
        )

        # Deduplicate hard negatives excluding the top answer
        unique_negs: List[CandidatePath] = []
        seen_neg = set()
        for n in hard_negs:
            if n.target != top.target and n.target not in seen_neg:
                seen_neg.add(n.target)
                unique_negs.append(n)

        return VerifiedAnswer(
            answer_entity_id=ent.id,
            answer_entity_name=ent.name,
            answer_entity_type=ent.entity_type,
            ranked_candidates=ranked,
            hard_negatives=unique_negs[:4],
            faithfulness_score=faith,
            hallucination_risk=risk,
            is_grounded=faith >= 0.50,
            evidence_chain_text=chain_text,
            generated_answer=generated,
        )
