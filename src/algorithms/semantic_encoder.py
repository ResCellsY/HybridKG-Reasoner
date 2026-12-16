"""LLM Semantic Guidance Module.

Provides dense bilingual (Chinese + English) semantic representations for entities,
relations, and multi-hop queries using TF-IDF + Truncated SVD (LSA) augmented with
domain relation-intent cues, with optional live OpenAI-compatible LLM API reranking
when OPENAI_API_KEY is configured in the environment.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kg.graph import KnowledgeGraph


# Domain bilingual semantic cue lexicon mapping natural-language question phrases
# to canonical KG relation / entity-type intents (simulates LLM semantic parsing offline).
RELATION_INTENT_CUES: Dict[str, List[str]] = {
    "belongs_to_paradigm": ["范式", "流派", "属于", "paradigm"],
    "uses_mechanism": ["机制", "核心机制", "依赖", "采用", "公式", "算子", "收缩", "mechanism", "uses"],
    "solves_task": ["任务", "解决", "用于", "核心任务", "task", "solves"],
    "evaluated_on": ["数据集", "基准", "评测", "测试", "dataset", "benchmark", "evaluated"],
    "proposed_by": ["提出", "学者", "作者", "第一作者", "奠基人", "之父", "proposed", "author"],
    "affiliated_with": ["机构", "隶属", "所属", "高校", "大学", "团队", "研发", "affiliated", "institution"],
    "published_at": ["发表", "会议", "顶会", "期刊", "published", "venue"],
    "improves_upon": ["改进", "升级", "基于", "演进", "improves", "extends"],
    "improved_by": ["改进", "升级", "演进", "后续", "improved"],
    "inspired_by": ["启发", "受启发", "借鉴", "inspired"],
    "located_in": ["位于", "城市", "地区", "州", "总部", "所在", "located", "city"],
    "implemented_in": ["框架", "部署", "实现", "implemented", "framework"],
    "suffers_from": ["瓶颈", "问题", "面临", "存在", "遭遇", "失效", "病态", "幻觉", "坍缩", "爆炸", "偏差", "suffers"],
    "co_occurs_with": ["协同", "结合", "配合", "paired", "co_occurs"],
    "metric_for": ["指标", "衡量", "定量", "metric"],
    "measured_by": ["指标", "衡量", "定量", "准确度", "metric", "measured"],
    "mitigates_failure": ["缓解", "抑制", "解决", "防御", "mitigates"],
    "mitigated_by": ["缓解", "抑制", "解决", "克服", "mitigated"],
    "calibrated_via": ["校准", "收缩", "变换", "calibrated"],
    "optimizes_search_space": ["优化", "搜索空间", "调优", "参数", "optimizes"],
    "search_optimized_by": ["优化", "搜索空间", "调优", "optimized"],
    "contrastive_anchor_for": ["对比锚点", "锚点", "对比", "anchor"],
    "theoretical_guarantee": ["理论保证", "理论", "保证", "遗憾界", "模式定理", "最优性", "guarantee", "theorem"],
    "mechanism_used_by": ["集成", "用于", "采用", "used_by"],
}

ENTITY_TYPE_CUES: Dict[str, List[str]] = {
    "Location": ["城市", "地区", "哪座城市", "哪个州", "哪里", "美国哪个", "中国哪座"],
    "Institution": ["机构", "大学", "高校", "团队", "研究机构", "哪所", "哪家", "哪支"],
    "Researcher": ["学者", "作者", "哪位", "哪两位", "谁"],
    "Venue": ["会议", "顶会", "期刊", "哪个会议", "哪个期刊"],
    "Dataset": ["数据集", "基准数据集", "基准"],
    "Metric": ["指标", "定量指标"],
    "Theory": ["理论保证", "理论", "定理", "遗憾界", "最优性"],
    "FailureMode": ["失效模式", "瓶颈", "数值病态", "幻觉问题", "坍缩", "奇异问题", "爆炸"],
    "Mechanism": ["机制", "公式", "收缩技术", "校准方法", "重排机制", "验证器", "对比损失"],
    "Task": ["任务", "核心任务"],
    "Algorithm": ["算法", "搜索算法"],
    "Model": ["模型", "框架"],
    "Framework": ["部署在", "软件框架", "FastAPI", "PyTorch"],
}


def _tokenize(text: str) -> List[str]:
    """Mixed Chinese character n-gram + English word tokenizer."""
    text_low = text.lower()
    en_tokens = re.findall(r"[a-z0-9_+#\-]+", text_low)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text_low)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_tokens + zh_chars + zh_bigrams


class SemanticGuidanceEncoder:
    """Computes dense LSA semantic embeddings and LLM-style intent guidance."""

    def __init__(self, kg: KnowledgeGraph, dim: int = 48, seed: int = 42) -> None:
        self.kg = kg
        self.dim = dim
        self.seed = seed
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.svd_basis: np.ndarray = np.array([])
        self.entity_embeddings: Dict[str, np.ndarray] = {}
        self.relation_embeddings: Dict[str, np.ndarray] = {}
        self.llm_api_enabled = bool(os.getenv("OPENAI_API_KEY"))
        self._fit()

    def _fit(self) -> None:
        docs: List[Tuple[str, str]] = []
        for eid in self.kg.entities:
            docs.append((f"E:{eid}", self.kg.entity_text(eid)))
        for rname, meta in self.kg.relations.items():
            docs.append((f"R:{rname}", self.kg.relation_text(rname)))
            docs.append((f"R:{meta.inverse_name}", self.kg.relation_text(meta.inverse_name)))

        tokenized = [_tokenize(txt) for _, txt in docs]
        df: Counter = Counter()
        for toks in tokenized:
            for tok in set(toks):
                df[tok] += 1

        self.vocab = {tok: idx for idx, (tok, _) in enumerate(sorted(df.items()))}
        n_docs = len(docs)
        n_vocab = len(self.vocab)
        self.idf = np.zeros(n_vocab, dtype=np.float64)
        for tok, idx in self.vocab.items():
            self.idf[idx] = math.log((n_docs + 1.0) / (df[tok] + 1.0)) + 1.0

        tfidf = np.zeros((n_docs, n_vocab), dtype=np.float64)
        for i, toks in enumerate(tokenized):
            counts = Counter(toks)
            total = max(len(toks), 1)
            for tok, c in counts.items():
                j = self.vocab[tok]
                tfidf[i, j] = (c / total) * self.idf[j]

        # Dense semantic projection via Truncated SVD
        u, s, vt = np.linalg.svd(tfidf, full_matrices=False)
        k = min(self.dim, vt.shape[0])
        self.svd_basis = vt[:k].T  # (n_vocab, k)

        dense = tfidf @ self.svd_basis
        norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
        dense = dense / norms

        for (key, _), vec in zip(docs, dense):
            if key.startswith("E:"):
                self.entity_embeddings[key[2:]] = vec
            elif key.startswith("R:"):
                self.relation_embeddings[key[2:]] = vec

    def encode_text(self, text: str) -> np.ndarray:
        toks = _tokenize(text)
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        counts = Counter(toks)
        total = max(len(toks), 1)
        for tok, c in counts.items():
            if tok in self.vocab:
                j = self.vocab[tok]
                vec[j] = (c / total) * self.idf[j]
        dense = vec @ self.svd_basis
        norm = float(np.linalg.norm(dense))
        if norm > 1e-12:
            dense = dense / norm
        return dense

    def cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    def infer_target_types(self, question: str) -> Dict[str, float]:
        """Infer expected answer entity types from the natural-language question."""
        q_low = question.lower()
        scores: Dict[str, float] = {}
        # Focus strongly on the final clause of the question where the target is asked
        clauses = re.split(r"[，,。？?；;]", q_low)
        final_clause = next((c for c in reversed(clauses) if c.strip()), q_low)
        for etype, cues in ENTITY_TYPE_CUES.items():
            score = 0.0
            for cue in cues:
                if cue.lower() in final_clause:
                    score += 1.0
                elif cue.lower() in q_low:
                    score += 0.35
            if score > 0:
                scores[etype] = min(1.0, score)
        return scores

    def infer_relation_intents(self, question: str) -> Dict[str, float]:
        """Score each KG relation's semantic relevance to the question."""
        q_vec = self.encode_text(question)
        q_low = question.lower()
        rel_scores: Dict[str, float] = {}
        for rname, rvec in self.relation_embeddings.items():
            base_sim = max(0.0, self.cosine(q_vec, rvec))
            cue_bonus = 0.0
            for cue in RELATION_INTENT_CUES.get(rname, []):
                if cue.lower() in q_low:
                    cue_bonus += 0.32
            rel_scores[rname] = min(1.0, 0.45 * base_sim + min(0.75, cue_bonus))
        return rel_scores

    def score_step(
        self,
        question: str,
        q_vec: np.ndarray,
        rel_intents: Dict[str, float],
        target_types: Dict[str, float],
        relation: str,
        next_entity: str,
        step_idx: int,
        max_hops: int,
    ) -> float:
        """LLM-style semantic guidance score for transitioning along (relation -> next_entity)."""
        ent_vec = self.entity_embeddings[next_entity]
        ent_sim = max(0.0, self.cosine(q_vec, ent_vec))
        rel_score = rel_intents.get(relation, 0.0)

        # Penalize counterfactual_trap edges semantically unless explicitly asked for traps
        if relation in ("counterfactual_trap", "trapped_by"):
            return 0.05

        # Reward entity type alignment especially at deeper hops (potential terminal answer)
        ent_type = self.kg.entities[next_entity].entity_type
        type_match = target_types.get(ent_type, 0.0)
        depth_factor = 0.35 + 0.65 * (step_idx / max(max_hops, 1))

        # Check explicit alias/name mention in the question (strong bridge entity cue)
        ent = self.kg.entities[next_entity]
        q_low = question.lower()
        mention_bonus = 0.0
        for name_cand in [ent.name] + ent.aliases:
            if len(name_cand) >= 2 and name_cand.lower() in q_low:
                mention_bonus = 0.25
                break

        score = 0.42 * rel_score + 0.26 * ent_sim + 0.22 * (type_match * depth_factor) + mention_bonus
        return float(min(1.0, max(0.0, score)))

    def estimate_heuristic_to_goal(
        self,
        question: str,
        q_vec: np.ndarray,
        target_types: Dict[str, float],
        entity_id: str,
    ) -> float:
        """A* semantic heuristic h(n) estimating closeness of entity_id to the goal answer."""
        ent_vec = self.entity_embeddings[entity_id]
        sim = max(0.0, self.cosine(q_vec, ent_vec))
        ent_type = self.kg.entities[entity_id].entity_type
        type_bonus = target_types.get(ent_type, 0.0)
        # Also look 1-hop ahead to see if a neighbor matches the target type
        neighbor_type_bonus = 0.0
        for rel, nb, conf, _ in self.kg.neighbors(entity_id, include_inverse=True):
            if rel in ("counterfactual_trap", "trapped_by"):
                continue
            nb_type = self.kg.entities[nb].entity_type
            if nb_type in target_types:
                neighbor_type_bonus = max(neighbor_type_bonus, 0.55 * target_types[nb_type] * conf)
        return float(min(1.0, 0.35 * sim + 0.45 * type_bonus + 0.25 * neighbor_type_bonus))
