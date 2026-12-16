"""One-command entry point for HybridKG-Reasoner.

Usage:
    python run.py --mode web      # Launch FastAPI + Interactive Web Visualization UI (default)
    python run.py --mode bench    # Run reproducible GA + Benchmark + Ablation suite & generate figures
    python run.py --mode demo     # Print CLI multi-hop reasoning & anti-hallucination demo
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="HybridKG-Reasoner Launcher")
    parser.add_argument(
        "--mode",
        choices=["web", "bench", "demo"],
        default="web",
        help="Execution mode: web (FastAPI UI), bench (full experiments), demo (CLI trace).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web server host")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent

    if args.mode == "bench":
        from src.evaluation.run_benchmarks import run_full_experiment_suite

        data = run_full_experiment_suite(
            output_dir=root / "results",
            figures_dir=root / "docs" / "figures",
        )
        print("\n=== HybridKG-Reasoner Full Benchmark Summary ===")
        for row in data["experiments"]:
            print(
                f"{row['method_name']:32s} | Hits@1={row['hits_at_1']:6.2f}% | "
                f"MRR={row['mrr']:6.2f}% | PathF1={row['path_f1']:6.2f}% | "
                f"HR={row['hallucination_rate']:5.2f}% | Nodes={row['avg_nodes_expanded']:5.1f}"
            )
    elif args.mode == "demo":
        from src.algorithms.pipeline import HybridKGReasoner, ReasonerConfig
        from src.kg.benchmark_data import build_ai_science_kg, build_benchmark_questions

        kg = build_ai_science_kg()
        reasoner = HybridKGReasoner(kg)
        qs = build_benchmark_questions()
        for q in (qs[18], qs[28], qs[40]):
            out = reasoner.reason(q.question, source_entity=q.source_entity, config=ReasonerConfig())
            print(f"\n[{q.qid} | {q.num_hops}-hop] {q.question}")
            print(f"  Gold Target : {kg.entities[q.target_entity].name}")
            print(f"  Predicted   : {out.verified_answer.answer_entity_name} (Faithfulness={out.verified_answer.faithfulness_score:.2f}, Risk={out.verified_answer.hallucination_risk})")
            print(f"  Evidence    : {out.verified_answer.evidence_chain_text}")
    else:
        import uvicorn

        print(f"Starting HybridKG-Reasoner Web UI at http://{args.host}:{args.port}")
        uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
