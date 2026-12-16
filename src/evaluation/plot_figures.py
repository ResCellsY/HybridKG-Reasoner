"""Publication-quality academic figure generator (300 DPI) for the course paper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#334155"
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["grid.color"] = "#CBD5E1"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.65


def generate_all_figures(payload: Dict[str, object], figures_dir: str | Path = "docs/figures") -> List[str]:
    _configure_matplotlib()
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    experiments = payload["experiments"]
    ga_data = payload["ga_optimization"]

    # ------------------------------------------------------------------
    # Fig 1: Main Baseline Comparison (Hits@1, Hits@3, MRR, Path F1)
    # ------------------------------------------------------------------
    baseline_names = [
        "BFS (Uninformed)",
        "A* Search (Classic)",
        "MCTS (UCT)",
        "Hybrid A*+MCTS (No GA/Cal/RAG)",
        "HybridKG-Reasoner (Full)",
    ]
    short_labels = ["BFS\n(无启发式)", "A* Search\n(经典启发式)", "MCTS\n(UCT搜索)", "Hybrid\nA*+MCTS", "HybridKG-Reasoner\n(本文完整框架)"]
    rows = [next(r for r in experiments if r["method_name"] == n) for n in baseline_names]

    x = np.arange(len(rows))
    width = 0.20
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    b1 = ax.bar(x - 1.5 * width, [r["hits_at_1"] for r in rows], width, label="Hits@1 (%)", color="#2563EB")
    b2 = ax.bar(x - 0.5 * width, [r["hits_at_3"] for r in rows], width, label="Hits@3 (%)", color="#0EA5E9")
    b3 = ax.bar(x + 0.5 * width, [r["mrr"] for r in rows], width, label="MRR (%)", color="#10B981")
    b4 = ax.bar(x + 1.5 * width, [r["path_f1"] for r in rows], width, label="Path F1 (%)", color="#8B5CF6")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("指标得分 (%)", fontsize=11)
    ax.set_title("图 1：不同搜索与推理框架在 AI-SciKG-Bench 多跳评测集上的主对比实验", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=4, frameon=True, fontsize=9)
    fig.tight_layout()
    p1 = fig_dir / "fig1_main_comparison.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    generated.append(str(p1))

    # ------------------------------------------------------------------
    # Fig 2: Ablation Study (Hits@1, Few-Shot Hits@1, Hallucination Rate)
    # ------------------------------------------------------------------
    ablation_names = [
        "HybridKG-Reasoner (Full)",
        "w/o GA Optimization",
        "w/o Few-Shot Calibration",
        "w/o Contrastive RAG",
        "w/o Semantic Guidance",
    ]
    ab_labels = [
        "完整框架\n(Full)",
        "去除遗传优化\n(w/o GA)",
        "去除特征校准\n(w/o Cal)",
        "去除对比检索\n(w/o C-RAG)",
        "去除语义引导\n(w/o Sem)",
    ]
    ab_rows = [next(r for r in experiments if r["method_name"] == n) for n in ablation_names]

    x2 = np.arange(len(ab_rows))
    w2 = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=300)
    a1 = ax.bar(x2 - w2, [r["hits_at_1"] for r in ab_rows], w2, label="总体 Hits@1 (%) ↑", color="#1D4ED8")
    a2 = ax.bar(x2, [r["few_shot_hits_at_1"] for r in ab_rows], w2, label="小样本关系 Hits@1 (%) ↑", color="#059669")
    a3 = ax.bar(x2 + w2, [r["hallucination_rate"] for r in ab_rows], w2, label="幻觉率 HR (%) ↓", color="#DC2626")

    for bars in (a1, a2, a3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylabel("百分比 (%)", fontsize=11)
    ax.set_title("图 2：核心模块消融实验对比（总体精度、小样本关系召回与幻觉抑制率）", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x2)
    ax.set_xticklabels(ab_labels, fontsize=9.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    p2 = fig_dir / "fig2_ablation_study.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    generated.append(str(p2))

    # ------------------------------------------------------------------
    # Fig 3: Multi-Hop Depth Analysis (1-hop to 4-hop Hits@1 & HR)
    # ------------------------------------------------------------------
    hops = ["1-hop", "2-hop", "3-hop", "4-hop"]
    cmp_models = [
        ("BFS (Uninformed)", "BFS (无启发式)", "#94A3B8", "o--"),
        ("A* Search (Classic)", "A* Search", "#F59E0B", "s-."),
        ("MCTS (UCT)", "MCTS (UCT)", "#8B5CF6", "^:"),
        ("HybridKG-Reasoner (Full)", "HybridKG-Reasoner (本文)", "#2563EB", "D-"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=300)

    for m_key, m_label, color, fmt in cmp_models:
        row = next(r for r in experiments if r["method_name"] == m_key)
        h1_vals = [row["hop_breakdown"][h]["hits_at_1"] for h in hops]
        hr_vals = [row["hop_breakdown"][h]["hallucination_rate"] for h in hops]
        ax1.plot(hops, h1_vals, fmt, color=color, linewidth=2.2, markersize=6.5, label=m_label)
        ax2.plot(hops, hr_vals, fmt, color=color, linewidth=2.2, markersize=6.5, label=m_label)

    ax1.set_title("(a) 不同推理跳数下的 Hits@1 准确率 (↑)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Hits@1 (%)", fontsize=10.5)
    ax1.set_ylim(-5, 108)
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=8.5)

    ax2.set_title("(b) 不同推理跳数下的事实幻觉率 HR (↓)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Hallucination Rate (%)", fontsize=10.5)
    ax2.set_ylim(-5, 108)
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("图 3：推理跳数（1-hop 至 4-hop）对多跳准确率与幻觉抑制的影响分析", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = fig_dir / "fig3_multihop_analysis.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p3))

    # ------------------------------------------------------------------
    # Fig 4: Genetic Algorithm Convergence Curve + Optimized Weights
    # ------------------------------------------------------------------
    gens = list(range(1, len(ga_data["history_best"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), dpi=300)

    ax1.plot(gens, ga_data["history_best"], "o-", color="#2563EB", linewidth=2.2, label="最优个体适应度 (Best Fitness)")
    ax1.plot(gens, ga_data["history_mean"], "s--", color="#10B981", linewidth=1.8, label="种群平均适应度 (Mean Fitness)")
    ax1.fill_between(gens, ga_data["history_mean"], ga_data["history_best"], color="#93C5FD", alpha=0.22)
    ax1.set_xlabel("演化代数 (Generation)", fontsize=10.5)
    ax1.set_ylabel("综合适应度值 (Fitness)", fontsize=10.5)
    ax1.set_title("(a) 遗传算法演化收敛曲线", fontsize=11, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5)

    w_dict = ga_data["best_weights"]
    w_keys = list(w_dict.keys())
    w_vals = [w_dict[k] for k in w_keys]
    colors = ["#64748B", "#2563EB", "#0EA5E9", "#10B981", "#8B5CF6", "#F59E0B", "#EF4444"]
    bars = ax2.barh(w_keys, w_vals, color=colors)
    for bar in bars:
        w = bar.get_width()
        ax2.annotate(f"{w:.3f}", xy=(w, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                     textcoords="offset points", va="center", fontsize=8.5)
    ax2.set_xlabel("优化后权重值", fontsize=10.5)
    ax2.set_title("(b) GA 演化得到的最优混合启发式权重向量", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(w_vals) * 1.25)
    ax2.grid(axis="x")

    fig.suptitle("图 4：遗传算法（GA）超参数与混合搜索权重演化优化分析", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    p4 = fig_dir / "fig4_ga_convergence.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(p4))

    return generated
