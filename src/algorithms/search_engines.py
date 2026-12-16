"""Classic Heuristic Search (BFS, A*, MCTS) and Hybrid A*+MCTS Path Search Engines
for Multi-Hop Knowledge Graph Reasoning."""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kg.graph import KnowledgeGraph
from .feature_calibration import FewShotFeatureCalibrator
from .semantic_encoder import SemanticGuidanceEncoder


@dataclass
class SearchConfig:
    """Hyperparameter vector optimizable by Genetic Algorithm (GA)."""

    w_g: float = 0.25             # Weight for path cost g(n)
    w_h: float = 0.55             # Weight for A* heuristic h(n)
    w_sem: float = 0.70           # Weight for LLM semantic step guidance
    w_cal: float = 0.45           # Weight for few-shot feature calibration
    w_uct: float = 1.15           # UCT exploration constant c in MCTS
    w_deg: float = 0.12           # Hub degree penalty to prevent shortcut bias
    lambda_contrast: float = 0.55 # Contrastive RAG hard-negative suppression weight
    max_hops: int = 4
    max_expansions: int = 120
    mcts_simulations: int = 65
    top_k_paths: int = 8
    use_semantic_guidance: bool = True
    use_feature_calibration: bool = True
    seed: int = 42

    def to_vector(self) -> List[float]:
        return [
            self.w_g,
            self.w_h,
            self.w_sem,
            self.w_cal,
            self.w_uct,
            self.w_deg,
            self.lambda_contrast,
        ]

    @classmethod
    def from_vector(cls, vec: List[float], base: Optional["SearchConfig"] = None) -> "SearchConfig":
        cfg = SearchConfig() if base is None else SearchConfig(**base.__dict__)
        cfg.w_g = float(vec[0])
        cfg.w_h = float(vec[1])
        cfg.w_sem = float(vec[2])
        cfg.w_cal = float(vec[3])
        cfg.w_uct = float(vec[4])
        cfg.w_deg = float(vec[5])
        cfg.lambda_contrast = float(vec[6])
        return cfg


@dataclass
class PathStep:
    head: str
    relation: str
    tail: str
    confidence: float
    semantic_score: float
    calibration_score: float
    is_few_shot: bool


@dataclass
class CandidatePath:
    entities: List[str]
    steps: List[PathStep]
    g_cost: float
    h_score: float
    semantic_avg: float
    calibration_avg: float
    mcts_value: float = 0.0
    raw_score: float = 0.0
    contrastive_score: float = 0.0
    faithfulness: float = 0.0
    is_pruned_distractor: bool = False
    search_source: str = "hybrid"

    @property
    def target(self) -> str:
        return self.entities[-1]

    @property
    def num_hops(self) -> int:
        return len(self.steps)

    def triples(self) -> List[Tuple[str, str, str]]:
        return [(s.head, s.relation, s.tail) for s in self.steps]


@dataclass
class SearchResult:
    candidates: List[CandidatePath]
    pruned_distractors: List[CandidatePath]
    nodes_expanded: int
    algorithm: str
    trace: List[Dict[str, object]] = field(default_factory=list)


def _evaluate_step(
    kg: KnowledgeGraph,
    encoder: SemanticGuidanceEncoder,
    calibrator: FewShotFeatureCalibrator,
    question: str,
    q_vec: np.ndarray,
    rel_intents: Dict[str, float],
    target_types: Dict[str, float],
    head: str,
    relation: str,
    tail: str,
    confidence: float,
    step_idx: int,
    cfg: SearchConfig,
) -> PathStep:
    if cfg.use_semantic_guidance:
        sem_s = encoder.score_step(
            question, q_vec, rel_intents, target_types, relation, tail, step_idx, cfg.max_hops
        )
    else:
        # Pure lexical overlap fallback without semantic guidance
        ent_name = kg.entities[tail].name.lower()
        sem_s = 0.35 if ent_name in question.lower() else 0.12

    cal_s = calibrator.calibrated_transition_score(
        head, relation, tail, q_vec, enable_calibration=cfg.use_feature_calibration
    )
    is_fs = kg.is_few_shot_relation(relation)
    return PathStep(
        head=head,
        relation=relation,
        tail=tail,
        confidence=confidence,
        semantic_score=round(sem_s, 4),
        calibration_score=round(cal_s, 4),
        is_few_shot=is_fs,
    )


def _score_candidate_path(
    kg: KnowledgeGraph,
    encoder: SemanticGuidanceEncoder,
    question: str,
    q_vec: np.ndarray,
    target_types: Dict[str, float],
    entities: List[str],
    steps: List[PathStep],
    cfg: SearchConfig,
    mcts_val: float = 0.0,
    source: str = "astar",
) -> CandidatePath:
    if not steps:
        return CandidatePath(entities=entities, steps=[], g_cost=0.0, h_score=0.0, semantic_avg=0.0, calibration_avg=0.0)

    sem_avg = float(np.mean([s.semantic_score for s in steps]))
    cal_avg = float(np.mean([s.calibration_score for s in steps]))
    conf_min = float(min(s.confidence for s in steps))
    conf_avg = float(np.mean([s.confidence for s in steps]))

    # Step cost g(n): hop length + low-confidence penalty + hub-degree shortcut penalty
    deg_pen = float(np.mean([math.log1p(kg.degree(s.tail)) / 4.0 for s in steps]))
    g_cost = 0.14 * len(steps) + 0.45 * (1.0 - conf_avg) + cfg.w_deg * deg_pen

    # Heuristic h(n) at terminal node
    target_id = entities[-1]
    if cfg.use_semantic_guidance:
        h_score = encoder.estimate_heuristic_to_goal(question, q_vec, target_types, target_id)
        t_type = kg.entities[target_id].entity_type
        type_match = target_types.get(t_type, 0.0)
    else:
        h_score = 0.15
        type_match = 0.0

    # Relation diversity bonus (avoid redundant back-and-forth or repeated relations unless needed)
    unique_rels = len({s.relation for s in steps})
    rel_div = unique_rels / len(steps)

    # Combined priority score
    raw_score = (
        cfg.w_sem * sem_avg
        + cfg.w_cal * cal_avg
        + cfg.w_h * (0.55 * h_score + 0.45 * type_match)
        + 0.28 * conf_min
        + 0.08 * rel_div
        + 0.25 * mcts_val
        - cfg.w_g * g_cost
    )

    return CandidatePath(
        entities=entities,
        steps=steps,
        g_cost=round(g_cost, 4),
        h_score=round(h_score, 4),
        semantic_avg=round(sem_avg, 4),
        calibration_avg=round(cal_avg, 4),
        mcts_value=round(mcts_val, 4),
        raw_score=round(float(raw_score), 4),
        search_source=source,
    )


class BFSSearch:
    """Uninformed Breadth-First Search baseline."""

    def __init__(self, kg: KnowledgeGraph, encoder: SemanticGuidanceEncoder, calibrator: FewShotFeatureCalibrator) -> None:
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator

    def search(self, question: str, source_entity: str, cfg: SearchConfig) -> SearchResult:
        q_vec = self.encoder.encode_text(question)
        rel_intents = self.encoder.infer_relation_intents(question)
        target_types = self.encoder.infer_target_types(question)

        queue: deque = deque([(source_entity, [source_entity], [])])
        candidates: List[CandidatePath] = []
        nodes_expanded = 0

        while queue and nodes_expanded < cfg.max_expansions:
            curr, ent_path, step_path = queue.popleft()
            nodes_expanded += 1
            if len(step_path) >= cfg.max_hops:
                continue

            for rel, nb, conf, _ in self.kg.neighbors(curr, include_inverse=True):
                if nb in ent_path:
                    continue
                step = _evaluate_step(
                    self.kg, self.encoder, self.calibrator, question, q_vec,
                    rel_intents, target_types, curr, rel, nb, conf, len(step_path) + 1, cfg
                )
                new_ents = ent_path + [nb]
                new_steps = step_path + [step]
                # Uninformed BFS scores only by shallow hop count + edge confidence
                bfs_score = 1.0 / (1.0 + 0.5 * len(new_steps)) + 0.2 * conf
                cand = CandidatePath(
                    entities=new_ents,
                    steps=new_steps,
                    g_cost=round(0.25 * len(new_steps), 4),
                    h_score=0.0,
                    semantic_avg=round(float(np.mean([s.semantic_score for s in new_steps])), 4),
                    calibration_avg=round(float(np.mean([s.calibration_score for s in new_steps])), 4),
                    raw_score=round(bfs_score, 4),
                    search_source="bfs",
                )
                candidates.append(cand)
                if len(new_steps) < cfg.max_hops:
                    queue.append((nb, new_ents, new_steps))

        candidates.sort(key=lambda c: c.raw_score, reverse=True)
        return SearchResult(
            candidates=candidates[: cfg.top_k_paths],
            pruned_distractors=candidates[cfg.top_k_paths : cfg.top_k_paths + 4],
            nodes_expanded=nodes_expanded,
            algorithm="BFS",
        )


class AStarSearch:
    """Informed A* Heuristic Path Search minimizing f(n) = w_g * g(n) - w_h * h(n)."""

    def __init__(self, kg: KnowledgeGraph, encoder: SemanticGuidanceEncoder, calibrator: FewShotFeatureCalibrator) -> None:
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator

    def search(self, question: str, source_entity: str, cfg: SearchConfig) -> SearchResult:
        q_vec = self.encoder.encode_text(question)
        rel_intents = self.encoder.infer_relation_intents(question)
        target_types = self.encoder.infer_target_types(question)

        # Max-priority queue implemented via negative priority
        counter = 0
        pq: List[Tuple[float, int, str, List[str], List[PathStep]]] = []
        heapq.heappush(pq, (0.0, counter, source_entity, [source_entity], []))

        best_by_target: Dict[str, CandidatePath] = {}
        pruned: List[CandidatePath] = []
        trace: List[Dict[str, object]] = []
        nodes_expanded = 0

        while pq and nodes_expanded < cfg.max_expansions:
            neg_prio, _, curr, ent_path, step_path = heapq.heappop(pq)
            nodes_expanded += 1

            if len(trace) < 12 and step_path:
                trace.append({
                    "stage": "A* Expansion",
                    "step": nodes_expanded,
                    "entity": self.kg.entities[curr].name,
                    "hops": len(step_path),
                    "priority": round(-neg_prio, 4),
                })

            if len(step_path) >= cfg.max_hops:
                continue

            for rel, nb, conf, _ in self.kg.neighbors(curr, include_inverse=True):
                if nb in ent_path:
                    continue
                step = _evaluate_step(
                    self.kg, self.encoder, self.calibrator, question, q_vec,
                    rel_intents, target_types, curr, rel, nb, conf, len(step_path) + 1, cfg
                )
                new_ents = ent_path + [nb]
                new_steps = step_path + [step]
                cand = _score_candidate_path(
                    self.kg, self.encoder, question, q_vec, target_types,
                    new_ents, new_steps, cfg, mcts_val=0.0, source="astar"
                )

                if rel in ("counterfactual_trap", "trapped_by") or conf < 0.65:
                    cand.is_pruned_distractor = True
                    pruned.append(cand)
                    # Still push with low priority if calibration/semantic disabled, else prune aggressively
                    if cfg.use_semantic_guidance:
                        continue

                prev = best_by_target.get(nb)
                if prev is None or cand.raw_score > prev.raw_score:
                    best_by_target[nb] = cand

                if len(new_steps) < cfg.max_hops:
                    counter += 1
                    # Priority balances accumulated path score + future potential
                    heapq.heappush(pq, (-cand.raw_score, counter, nb, new_ents, new_steps))

        ranked = sorted(best_by_target.values(), key=lambda c: c.raw_score, reverse=True)
        pruned.sort(key=lambda c: c.raw_score, reverse=True)
        return SearchResult(
            candidates=ranked[: cfg.top_k_paths],
            pruned_distractors=pruned[:4],
            nodes_expanded=nodes_expanded,
            algorithm="A* Search",
            trace=trace,
        )


class _MCTSNode:
    __slots__ = ("entity", "entities", "steps", "parent", "children", "visits", "total_value", "untried")

    def __init__(
        self,
        entity: str,
        entities: List[str],
        steps: List[PathStep],
        parent: Optional["_MCTSNode"],
        untried: List[Tuple[str, str, float]],
    ) -> None:
        self.entity = entity
        self.entities = entities
        self.steps = steps
        self.parent = parent
        self.children: List["_MCTSNode"] = []
        self.visits: int = 0
        self.total_value: float = 0.0
        self.untried = untried

    def uct_score(self, c_uct: float) -> float:
        if self.visits == 0:
            return float("inf")
        exploit = self.total_value / self.visits
        parent_v = self.parent.visits if self.parent is not None else 1
        explore = c_uct * math.sqrt(math.log(max(parent_v, 1) + 1.0) / self.visits)
        return exploit + explore


class MCTSSearch:
    """Monte Carlo Tree Search with UCB1/UCT Selection and Guided Rollouts."""

    def __init__(self, kg: KnowledgeGraph, encoder: SemanticGuidanceEncoder, calibrator: FewShotFeatureCalibrator) -> None:
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator

    def _valid_actions(self, entity: str, visited: List[str]) -> List[Tuple[str, str, float]]:
        actions = []
        for rel, nb, conf, _ in self.kg.neighbors(entity, include_inverse=True):
            if nb not in visited:
                actions.append((rel, nb, conf))
        return actions

    def search(self, question: str, source_entity: str, cfg: SearchConfig) -> SearchResult:
        rng = random.Random(cfg.seed)
        q_vec = self.encoder.encode_text(question)
        rel_intents = self.encoder.infer_relation_intents(question)
        target_types = self.encoder.infer_target_types(question)

        root = _MCTSNode(
            entity=source_entity,
            entities=[source_entity],
            steps=[],
            parent=None,
            untried=self._valid_actions(source_entity, [source_entity]),
        )

        best_by_target: Dict[str, CandidatePath] = {}
        pruned: List[CandidatePath] = []
        nodes_expanded = 0

        for _ in range(cfg.mcts_simulations):
            node = root
            # 1. Selection
            while not node.untried and node.children and len(node.steps) < cfg.max_hops:
                node = max(node.children, key=lambda ch: ch.uct_score(cfg.w_uct))

            # 2. Expansion
            if node.untried and len(node.steps) < cfg.max_hops:
                idx = rng.randrange(len(node.untried))
                rel, nb, conf = node.untried.pop(idx)
                step = _evaluate_step(
                    self.kg, self.encoder, self.calibrator, question, q_vec,
                    rel_intents, target_types, node.entity, rel, nb, conf, len(node.steps) + 1, cfg
                )
                new_ents = node.entities + [nb]
                new_steps = node.steps + [step]
                child = _MCTSNode(
                    entity=nb,
                    entities=new_ents,
                    steps=new_steps,
                    parent=node,
                    untried=self._valid_actions(nb, new_ents) if len(new_steps) < cfg.max_hops else [],
                )
                node.children.append(child)
                node = child
                nodes_expanded += 1

            # 3. Rollout (guided 1-2 step playout from expanded node)
            roll_ents = list(node.entities)
            roll_steps = list(node.steps)
            curr = node.entity
            while len(roll_steps) < cfg.max_hops:
                acts = self._valid_actions(curr, roll_ents)
                if not acts:
                    break
                # Epsilon-greedy guided rollout
                if rng.random() < 0.7:
                    scored_acts = []
                    for rel, nb, conf in acts:
                        st = _evaluate_step(
                            self.kg, self.encoder, self.calibrator, question, q_vec,
                            rel_intents, target_types, curr, rel, nb, conf, len(roll_steps) + 1, cfg
                        )
                        scored_acts.append((st.semantic_score + 0.5 * st.calibration_score + 0.2 * conf, st, nb))
                    scored_acts.sort(key=lambda x: x[0], reverse=True)
                    _, chosen_step, chosen_nb = scored_acts[0]
                else:
                    rel, chosen_nb, conf = rng.choice(acts)
                    chosen_step = _evaluate_step(
                        self.kg, self.encoder, self.calibrator, question, q_vec,
                        rel_intents, target_types, curr, rel, chosen_nb, conf, len(roll_steps) + 1, cfg
                    )
                roll_ents.append(chosen_nb)
                roll_steps.append(chosen_step)
                curr = chosen_nb

                cand_roll = _score_candidate_path(
                    self.kg, self.encoder, question, q_vec, target_types,
                    roll_ents, roll_steps, cfg, mcts_val=0.0, source="mcts"
                )
                prev = best_by_target.get(chosen_nb)
                if prev is None or cand_roll.raw_score > prev.raw_score:
                    best_by_target[chosen_nb] = cand_roll

            # Evaluate terminal node & rollout value
            reward = 0.0
            if node.steps:
                cand_node = _score_candidate_path(
                    self.kg, self.encoder, question, q_vec, target_types,
                    node.entities, node.steps, cfg, mcts_val=0.0, source="mcts"
                )
                reward = cand_node.raw_score
                if any(s.relation in ("counterfactual_trap", "trapped_by") or s.confidence < 0.65 for s in node.steps):
                    cand_node.is_pruned_distractor = True
                    pruned.append(cand_node)
                else:
                    prev = best_by_target.get(node.entity)
                    if prev is None or cand_node.raw_score > prev.raw_score:
                        best_by_target[node.entity] = cand_node

            # 4. Backpropagation
            back = node
            while back is not None:
                back.visits += 1
                back.total_value += reward
                back = back.parent

        # Attach MCTS mean value to discovered nodes
        def _collect_values(n: _MCTSNode) -> None:
            if n.steps and n.visits > 0 and n.entity in best_by_target:
                mean_v = n.total_value / n.visits
                c = best_by_target[n.entity]
                c.mcts_value = round(mean_v, 4)
            for ch in n.children:
                _collect_values(ch)

        _collect_values(root)
        ranked = sorted(best_by_target.values(), key=lambda c: c.raw_score + 0.15 * c.mcts_value, reverse=True)
        return SearchResult(
            candidates=ranked[: cfg.top_k_paths],
            pruned_distractors=pruned[:4],
            nodes_expanded=nodes_expanded,
            algorithm="MCTS",
        )


class HybridAStarMCTSSearch:
    """Two-Stage Hybrid A* + MCTS Path Search Engine.

    Stage 1 (A* Informed Pruning): Rapidly expands high-heuristic frontier paths while
            eliminating combinatorial noise and counterfactual trap shortcuts.
    Stage 2 (MCTS UCT Deepening): Performs UCT-guided rollouts from the top A* frontier
            nodes to escape local optima and discover deeper 3-4 hop reasoning chains,
            fusing A* path optimality with MCTS backed-up value estimates.
    """

    def __init__(self, kg: KnowledgeGraph, encoder: SemanticGuidanceEncoder, calibrator: FewShotFeatureCalibrator) -> None:
        self.kg = kg
        self.encoder = encoder
        self.calibrator = calibrator
        self.astar = AStarSearch(kg, encoder, calibrator)

    def search(self, question: str, source_entity: str, cfg: SearchConfig) -> SearchResult:
        rng = random.Random(cfg.seed)
        q_vec = self.encoder.encode_text(question)
        rel_intents = self.encoder.infer_relation_intents(question)
        target_types = self.encoder.infer_target_types(question)

        # Stage 1: A* Informed Frontier Discovery (uses ~60% of expansion budget)
        astar_cfg = SearchConfig(**cfg.__dict__)
        astar_cfg.max_expansions = max(30, int(cfg.max_expansions * 0.65))
        astar_cfg.top_k_paths = max(12, cfg.top_k_paths * 2)
        astar_res = self.astar.search(question, source_entity, astar_cfg)

        best_by_target: Dict[str, CandidatePath] = {c.target: c for c in astar_res.candidates}
        pruned = list(astar_res.pruned_distractors)
        trace = list(astar_res.trace[:6])
        nodes_expanded = astar_res.nodes_expanded

        # Stage 2: MCTS UCT Value Refinement & Multi-Hop Deepening from A* Frontier
        frontier = astar_res.candidates[:6]
        visits: Dict[str, int] = {c.target: 1 for c in frontier}
        value_sum: Dict[str, float] = {c.target: c.raw_score for c in frontier}
        total_sims = max(12, int(cfg.mcts_simulations * 0.6))

        for sim in range(total_sims):
            if not frontier:
                break
            # UCB1 selection over A* frontier seeds
            chosen = max(
                frontier,
                key=lambda c: (value_sum[c.target] / visits[c.target])
                + cfg.w_uct * math.sqrt(math.log(sim + 2.0) / visits[c.target]),
            )

            curr = chosen.target
            roll_ents = list(chosen.entities)
            roll_steps = list(chosen.steps)
            best_roll_reward = chosen.raw_score

            # Guided multi-hop rollout from selected frontier node
            while len(roll_steps) < cfg.max_hops:
                nbs = [
                    (rel, nb, conf)
                    for rel, nb, conf, _ in self.kg.neighbors(curr, include_inverse=True)
                    if nb not in roll_ents and rel not in ("counterfactual_trap", "trapped_by")
                ]
                if not nbs:
                    break

                scored_nbs = []
                for rel, nb, conf in nbs:
                    st = _evaluate_step(
                        self.kg, self.encoder, self.calibrator, question, q_vec,
                        rel_intents, target_types, curr, rel, nb, conf, len(roll_steps) + 1, cfg
                    )
                    s_val = cfg.w_sem * st.semantic_score + cfg.w_cal * st.calibration_score + 0.25 * conf
                    scored_nbs.append((s_val, st, nb))
                scored_nbs.sort(key=lambda x: x[0], reverse=True)

                # Soft exploration among top-2 neighbors
                pick_idx = 0 if (len(scored_nbs) == 1 or rng.random() < 0.78) else 1
                _, picked_step, picked_nb = scored_nbs[pick_idx]
                roll_ents.append(picked_nb)
                roll_steps.append(picked_step)
                curr = picked_nb
                nodes_expanded += 1

                cand_new = _score_candidate_path(
                    self.kg, self.encoder, question, q_vec, target_types,
                    roll_ents, roll_steps, cfg, mcts_val=0.0, source="hybrid_astar_mcts"
                )
                best_roll_reward = max(best_roll_reward, cand_new.raw_score)

                prev = best_by_target.get(picked_nb)
                if prev is None or cand_new.raw_score > prev.raw_score:
                    best_by_target[picked_nb] = cand_new

            visits[chosen.target] += 1
            value_sum[chosen.target] += best_roll_reward

        # Back-propagate refined MCTS value onto all candidate paths
        for tid, cand in best_by_target.items():
            if tid in visits:
                mcts_v = value_sum[tid] / visits[tid]
                cand.mcts_value = round(mcts_v, 4)
                cand.raw_score = round(0.82 * cand.raw_score + 0.18 * mcts_v, 4)
            cand.search_source = "hybrid_astar_mcts"

        ranked = sorted(best_by_target.values(), key=lambda c: c.raw_score, reverse=True)
        for idx, c in enumerate(ranked[:4]):
            trace.append({
                "stage": "MCTS UCT Refinement",
                "step": idx + 1,
                "entity": self.kg.entities[c.target].name,
                "hops": c.num_hops,
                "priority": c.raw_score,
            })

        return SearchResult(
            candidates=ranked[: cfg.top_k_paths],
            pruned_distractors=pruned[:4],
            nodes_expanded=nodes_expanded,
            algorithm="Hybrid A*+MCTS",
            trace=trace,
        )
