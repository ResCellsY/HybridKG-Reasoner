"""FastAPI Backend for HybridKG-Reasoner Interactive Visualization & Demo System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.algorithms.pipeline import HybridKGReasoner, ReasonerConfig
from src.kg.benchmark_data import build_ai_science_kg, build_benchmark_questions

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT_DIR / "results" / "benchmark_results.json"
FIGURES_DIR = ROOT_DIR / "docs" / "figures"
FRONTEND_FILE = ROOT_DIR / "frontend" / "index.html"

app = FastAPI(
    title="HybridKG-Reasoner API",
    description="面向知识图谱多跳推理的混合启发式搜索（A*/MCTS+GA）与对比检索抗幻觉推理系统",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

# Global initialized KG & Reasoner
kg = build_ai_science_kg()
benchmark_questions = build_benchmark_questions()
reasoner = HybridKGReasoner(kg, seed=42)

# Load GA-optimized weights if benchmark_results.json exists
if RESULTS_PATH.exists():
    try:
        _cached = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        _ga_vec = _cached.get("ga_optimization", {}).get("best_vector")
        if _ga_vec and len(_ga_vec) == 7:
            reasoner.set_ga_weights(_ga_vec)
    except Exception:
        pass


class ReasonRequest(BaseModel):
    question: str = Field(..., min_length=2)
    source_entity: Optional[str] = None
    search_mode: str = Field("hybrid", pattern="^(bfs|astar|mcts|hybrid)$")
    use_ga_weights: bool = True
    use_semantic_guidance: bool = True
    use_feature_calibration: bool = True
    use_contrastive_rag: bool = True
    max_hops: int = Field(4, ge=1, le=5)


class CompareRequest(BaseModel):
    question: str = Field(..., min_length=2)
    source_entity: Optional[str] = None
    max_hops: int = Field(4, ge=1, le=5)


def _serialize_candidate(cand: Any) -> Dict[str, Any]:
    return {
        "target_id": cand.target,
        "target_name": kg.entities[cand.target].name,
        "target_type": kg.entities[cand.target].entity_type,
        "num_hops": cand.num_hops,
        "entities": cand.entities,
        "entity_names": [kg.entities[eid].name for eid in cand.entities],
        "steps": [
            {
                "head": s.head,
                "head_name": kg.entities[s.head].name,
                "relation": s.relation,
                "tail": s.tail,
                "tail_name": kg.entities[s.tail].name,
                "confidence": s.confidence,
                "semantic_score": s.semantic_score,
                "calibration_score": s.calibration_score,
                "is_few_shot": s.is_few_shot,
            }
            for s in cand.steps
        ],
        "g_cost": cand.g_cost,
        "h_score": cand.h_score,
        "semantic_avg": cand.semantic_avg,
        "calibration_avg": cand.calibration_avg,
        "mcts_value": cand.mcts_value,
        "raw_score": cand.raw_score,
        "contrastive_score": cand.contrastive_score,
        "faithfulness": cand.faithfulness,
        "search_source": cand.search_source,
    }


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not FRONTEND_FILE.exists():
        return HTMLResponse("<h1>HybridKG-Reasoner Backend Running</h1>")
    return HTMLResponse(FRONTEND_FILE.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "HybridKG-Reasoner",
        "kg_entities": len(kg.entities),
        "kg_triples": len(kg.triples),
        "llm_api_enabled": reasoner.encoder.llm_api_enabled,
    }


@app.get("/api/kg/stats")
def kg_stats() -> Dict[str, Any]:
    return kg.stats()


@app.get("/api/kg/entities")
def list_entities() -> List[Dict[str, Any]]:
    return [
        {
            "id": e.id,
            "name": e.name,
            "type": e.entity_type,
            "description": e.description,
            "degree": kg.degree(e.id),
        }
        for e in sorted(kg.entities.values(), key=lambda x: x.name)
    ]


@app.get("/api/kg/subgraph")
def get_subgraph(center: str = "hybrid_kg_reasoner", hops: int = 2, max_nodes: int = 38) -> Dict[str, Any]:
    centers = [c.strip() for c in center.split(",") if c.strip() in kg.entities]
    if not centers:
        centers = ["hybrid_kg_reasoner"]
    return kg.export_subgraph(centers, hops=min(hops, 3), max_nodes=min(max_nodes, 60))


@app.get("/api/questions")
def list_questions() -> List[Dict[str, Any]]:
    return [
        {
            "qid": q.qid,
            "question": q.question,
            "source_entity": q.source_entity,
            "source_name": kg.entities[q.source_entity].name,
            "target_entity": q.target_entity,
            "target_name": kg.entities[q.target_entity].name,
            "num_hops": q.num_hops,
            "involves_few_shot": q.involves_few_shot,
            "has_hallucination_trap": q.has_hallucination_trap,
            "difficulty": q.difficulty,
            "explanation": q.explanation,
        }
        for q in benchmark_questions
    ]


@app.post("/api/reason")
def run_reasoning(req: ReasonRequest) -> Dict[str, Any]:
    cfg = ReasonerConfig(
        search_mode=req.search_mode,
        use_ga_weights=req.use_ga_weights,
        use_semantic_guidance=req.use_semantic_guidance,
        use_feature_calibration=req.use_feature_calibration,
        use_contrastive_rag=req.use_contrastive_rag,
        max_hops=req.max_hops,
    )
    try:
        out = reasoner.reason(
            question=req.question,
            source_entity=req.source_entity,
            config=cfg,
            config_name=f"{req.search_mode.upper()} Mode",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    top_entities = [out.source_entity]
    if out.verified_answer.ranked_candidates:
        top_entities.extend(out.verified_answer.ranked_candidates[0].entities)
    for neg in out.verified_answer.hard_negatives[:2]:
        top_entities.extend(neg.entities)

    subgraph = kg.export_subgraph(list(dict.fromkeys(top_entities)), hops=1, max_nodes=32)

    return {
        "question": out.question,
        "source_entity": out.source_entity,
        "source_name": kg.entities[out.source_entity].name,
        "algorithm": out.search_result.algorithm,
        "nodes_expanded": out.search_result.nodes_expanded,
        "latency_ms": out.latency_ms,
        "active_weights": out.active_weights,
        "trace": out.search_result.trace,
        "answer": {
            "entity_id": out.verified_answer.answer_entity_id,
            "entity_name": out.verified_answer.answer_entity_name,
            "entity_type": out.verified_answer.answer_entity_type,
            "faithfulness_score": out.verified_answer.faithfulness_score,
            "hallucination_risk": out.verified_answer.hallucination_risk,
            "is_grounded": out.verified_answer.is_grounded,
            "evidence_chain_text": out.verified_answer.evidence_chain_text,
            "generated_answer": out.verified_answer.generated_answer,
        },
        "ranked_candidates": [_serialize_candidate(c) for c in out.verified_answer.ranked_candidates[:5]],
        "hard_negatives": [_serialize_candidate(c) for c in out.verified_answer.hard_negatives[:3]],
        "subgraph": subgraph,
    }


@app.post("/api/compare")
def compare_methods(req: CompareRequest) -> Dict[str, Any]:
    """Run BFS, Classic A*, MCTS, and Full HybridKG-Reasoner side-by-side."""
    modes = [
        ("BFS (无启发式)", ReasonerConfig(search_mode="bfs", use_ga_weights=False, use_semantic_guidance=False, use_feature_calibration=False, use_contrastive_rag=False, max_hops=req.max_hops)),
        ("A* Search (经典)", ReasonerConfig(search_mode="astar", use_ga_weights=False, use_semantic_guidance=True, use_feature_calibration=False, use_contrastive_rag=False, max_hops=req.max_hops)),
        ("MCTS (UCT)", ReasonerConfig(search_mode="mcts", use_ga_weights=False, use_semantic_guidance=True, use_feature_calibration=False, use_contrastive_rag=False, max_hops=req.max_hops)),
        ("HybridKG-Reasoner (完整)", ReasonerConfig(search_mode="hybrid", use_ga_weights=True, use_semantic_guidance=True, use_feature_calibration=True, use_contrastive_rag=True, max_hops=req.max_hops)),
    ]
    rows = []
    for label, cfg in modes:
        out = reasoner.reason(req.question, source_entity=req.source_entity, config=cfg, config_name=label)
        top_cand = out.verified_answer.ranked_candidates[0] if out.verified_answer.ranked_candidates else None
        rows.append({
            "method": label,
            "answer_name": out.verified_answer.answer_entity_name,
            "answer_id": out.verified_answer.answer_entity_id,
            "faithfulness": out.verified_answer.faithfulness_score,
            "hallucination_risk": out.verified_answer.hallucination_risk,
            "nodes_expanded": out.search_result.nodes_expanded,
            "latency_ms": out.latency_ms,
            "path_preview": " → ".join(kg.entities[e].name for e in top_cand.entities) if top_cand else "无路径",
        })
    return {"question": req.question, "comparisons": rows}


@app.get("/api/benchmark/results")
def get_benchmark_results() -> Dict[str, Any]:
    if not RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not found. Run `python run.py --mode bench` first.",
        )
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
