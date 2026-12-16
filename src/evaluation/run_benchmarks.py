"""Reproducible Benchmark Suite Runner.

Executes:
1. Genetic Algorithm (GA) optimization on the training split (24 questions) to evolve
   optimal hybrid search weights and log generation-by-generation convergence.
2. Full comparative evaluation across 8 configurations (4 baselines + 4 ablations +
   Full HybridKG-Reasoner) on all 48 multi-hop questions.
3. Saves structured JSON results to results/benchmark_results.json and generates
   publication-ready 300-DPI figures in docs/figures/.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

from ..algorithms.genetic_optimizer import GeneticWeightOptimizer
from ..algorithms.pipeline import HybridKGReasoner, ReasonerConfig, UNOPTIMIZED_MANUAL_WEIGHTS
from ..kg.benchmark_data import build_ai_science_kg, build_benchmark_questions
from .metrics import evaluate_dataset


def run_full_experiment_suite(
    output_dir: str | Path = "results",
    figures_dir: str | Path = "docs/figures",
    ga_generations: int = 12,
    ga_population: int = 14,
) -> Dict[str, object]:
    kg = build_ai_science_kg()
    questions = build_benchmark_questions()
    reasoner = HybridKGReasoner(kg, seed=42)

    # Stratified split: every even index for GA fitness tuning, evaluate all + test split
    train_qs = [q for i, q in enumerate(questions) if i % 2 == 0]
    test_qs = [q for i, q in enumerate(questions) if i % 2 == 1]

    # Step 1: Run Genetic Algorithm to optimize search & contrastive weights
    def fitness_fn(chrom: List[float]) -> float:
        cfg = ReasonerConfig(
            search_mode="hybrid",
            use_ga_weights=True,
            use_semantic_guidance=True,
            use_feature_calibration=True,
            use_contrastive_rag=True,
            custom_weights=chrom,
            max_expansions=95,
            mcts_simulations=40,
            seed=42,
        )
        res = evaluate_dataset(reasoner, train_qs, cfg, "GA-Candidate")
        # Multi-objective fitness: accuracy + MRR + path F1 + hallucination suppression - node cost
        fit = (
            0.48 * (res.hits_at_1 / 100.0)
            + 0.22 * (res.mrr / 100.0)
            + 0.16 * (1.0 - res.hallucination_rate / 100.0)
            + 0.14 * (res.path_f1 / 100.0)
            - 0.025 * (res.avg_nodes_expanded / 100.0)
        )
        return float(fit)

    ga = GeneticWeightOptimizer(
        population_size=ga_population,
        generations=ga_generations,
        crossover_rate=0.80,
        mutation_rate=0.25,
        elitism=2,
        seed=42,
    )
    ga_summary = ga.optimize(fitness_fn, seed_chromosome=UNOPTIMIZED_MANUAL_WEIGHTS)
    reasoner.set_ga_weights(ga_summary.best_vector)

    # Step 2: Comparative Baselines + Ablation Studies on full 48-question benchmark
    experiments: List[tuple[str, str, ReasonerConfig]] = [
        (
            "BFS (Uninformed)",
            "baseline",
            ReasonerConfig(
                search_mode="bfs",
                use_ga_weights=False,
                use_semantic_guidance=False,
                use_feature_calibration=False,
                use_contrastive_rag=False,
            ),
        ),
        (
            "A* Search (Classic)",
            "baseline",
            ReasonerConfig(
                search_mode="astar",
                use_ga_weights=False,
                use_semantic_guidance=True,
                use_feature_calibration=False,
                use_contrastive_rag=False,
            ),
        ),
        (
            "MCTS (UCT)",
            "baseline",
            ReasonerConfig(
                search_mode="mcts",
                use_ga_weights=False,
                use_semantic_guidance=True,
                use_feature_calibration=False,
                use_contrastive_rag=False,
            ),
        ),
        (
            "Hybrid A*+MCTS (No GA/Cal/RAG)",
            "baseline",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=False,
                use_semantic_guidance=True,
                use_feature_calibration=False,
                use_contrastive_rag=False,
            ),
        ),
        # Ablations (removing one module at a time from Full)
        (
            "w/o Semantic Guidance",
            "ablation",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=True,
                use_semantic_guidance=False,
                use_feature_calibration=True,
                use_contrastive_rag=True,
            ),
        ),
        (
            "w/o Few-Shot Calibration",
            "ablation",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=True,
                use_semantic_guidance=True,
                use_feature_calibration=False,
                use_contrastive_rag=True,
            ),
        ),
        (
            "w/o Contrastive RAG",
            "ablation",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=True,
                use_semantic_guidance=True,
                use_feature_calibration=True,
                use_contrastive_rag=False,
            ),
        ),
        (
            "w/o GA Optimization",
            "ablation",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=False,
                use_semantic_guidance=True,
                use_feature_calibration=True,
                use_contrastive_rag=True,
            ),
        ),
        # Full Proposed Method
        (
            "HybridKG-Reasoner (Full)",
            "proposed",
            ReasonerConfig(
                search_mode="hybrid",
                use_ga_weights=True,
                use_semantic_guidance=True,
                use_feature_calibration=True,
                use_contrastive_rag=True,
            ),
        ),
    ]

    all_results = []
    test_only_full = None
    for name, group, cfg in experiments:
        summary = evaluate_dataset(reasoner, questions, cfg, name)
        entry = summary.to_dict()
        entry["group"] = group
        all_results.append(entry)
        if name == "HybridKG-Reasoner (Full)":
            test_only_full = evaluate_dataset(reasoner, test_qs, cfg, f"{name} [Held-out Test]").to_dict()

    payload = {
        "kg_stats": kg.stats(),
        "benchmark_stats": {
            "total_questions": len(questions),
            "train_split": len(train_qs),
            "test_split": len(test_qs),
            "few_shot_questions": sum(1 for q in questions if q.involves_few_shot),
            "trap_questions": sum(1 for q in questions if q.has_hallucination_trap),
            "hop_counts": {
                f"{h}-hop": sum(1 for q in questions if q.num_hops == h) for h in (1, 2, 3, 4)
            },
        },
        "ga_optimization": {
            "best_weights": ga_summary.best_weights,
            "best_vector": ga_summary.best_vector,
            "best_fitness": ga_summary.best_fitness,
            "history_best": ga_summary.history_best,
            "history_mean": ga_summary.history_mean,
            "generations": ga_summary.generations,
            "population_size": ga_summary.population_size,
        },
        "experiments": all_results,
        "held_out_test_full": test_only_full,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result_file = out_path / "benchmark_results.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # Generate high-res figures
    from .plot_figures import generate_all_figures

    generate_all_figures(payload, figures_dir=figures_dir)
    return payload


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2]
    data = run_full_experiment_suite(
        output_dir=base / "results",
        figures_dir=base / "docs" / "figures",
    )
    print("\n=== HybridKG-Reasoner Benchmark Results ===")
    for row in data["experiments"]:
        print(
            f"{row['method_name']:32s} | Hits@1={row['hits_at_1']:6.2f}% | "
            f"Hits@3={row['hits_at_3']:6.2f}% | MRR={row['mrr']:6.2f}% | "
            f"PathF1={row['path_f1']:6.2f}% | HR={row['hallucination_rate']:5.2f}% | "
            f"FS-H@1={row['few_shot_hits_at_1']:6.2f}% | Nodes={row['avg_nodes_expanded']:5.1f}"
        )
    print("\nGA Best Weights:", data["ga_optimization"]["best_weights"])
    print("GA Fitness Curve (Best):", data["ga_optimization"]["history_best"])
