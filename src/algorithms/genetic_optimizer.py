"""Genetic Algorithm (GA) Optimizer for Hybrid Multi-Hop Reasoning Search Weights.

Evolves the 7-dimensional heuristic & contrastive weight chromosome:
    theta = [w_g, w_h, w_sem, w_cal, w_uct, w_deg, lambda_contrast]
using tournament selection, blend/arithmetic crossover, Gaussian mutation,
and elitism to jointly maximize Hits@1, MRR, Path F1, and Hallucination Suppression
while penalizing excessive node expansions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np

from .search_engines import SearchConfig


PARAM_NAMES = ["w_g", "w_h", "w_sem", "w_cal", "w_uct", "w_deg", "lambda_contrast"]
PARAM_BOUNDS: List[Tuple[float, float]] = [
    (0.05, 0.80),  # w_g
    (0.15, 1.20),  # w_h
    (0.20, 1.40),  # w_sem
    (0.10, 1.20),  # w_cal
    (0.30, 2.00),  # w_uct
    (0.00, 0.45),  # w_deg
    (0.10, 1.20),  # lambda_contrast
]


@dataclass
class GARunSummary:
    best_weights: Dict[str, float]
    best_vector: List[float]
    best_fitness: float
    history_best: List[float] = field(default_factory=list)
    history_mean: List[float] = field(default_factory=list)
    generations: int = 0
    population_size: int = 0


class GeneticWeightOptimizer:
    """Real-coded Genetic Algorithm for optimizing HybridKG-Reasoner weights."""

    def __init__(
        self,
        population_size: int = 16,
        generations: int = 12,
        crossover_rate: float = 0.80,
        mutation_rate: float = 0.25,
        elitism: int = 2,
        seed: int = 42,
    ) -> None:
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.seed = seed

    def _random_chromosome(self, rng: random.Random) -> List[float]:
        return [rng.uniform(lo, hi) for lo, hi in PARAM_BOUNDS]

    def _clip(self, chrom: List[float]) -> List[float]:
        return [
            round(min(hi, max(lo, val)), 4)
            for val, (lo, hi) in zip(chrom, PARAM_BOUNDS)
        ]

    def _tournament_select(
        self, pop: List[List[float]], fits: List[float], rng: random.Random, k: int = 3
    ) -> List[float]:
        idxs = rng.sample(range(len(pop)), min(k, len(pop)))
        best_i = max(idxs, key=lambda i: fits[i])
        return list(pop[best_i])

    def _crossover(
        self, p1: List[float], p2: List[float], rng: random.Random
    ) -> Tuple[List[float], List[float]]:
        if rng.random() > self.crossover_rate:
            return list(p1), list(p2)
        alpha = rng.uniform(0.25, 0.75)
        c1 = [alpha * a + (1.0 - alpha) * b for a, b in zip(p1, p2)]
        c2 = [(1.0 - alpha) * a + alpha * b for a, b in zip(p1, p2)]
        return self._clip(c1), self._clip(c2)

    def _mutate(self, chrom: List[float], rng: random.Random, gen_ratio: float) -> List[float]:
        out = list(chrom)
        # Adaptive mutation scale decays across generations
        scale = 0.22 * (1.0 - 0.65 * gen_ratio)
        for i, (lo, hi) in enumerate(PARAM_BOUNDS):
            if rng.random() < self.mutation_rate:
                sigma = (hi - lo) * scale
                out[i] += rng.gauss(0.0, sigma)
        return self._clip(out)

    def optimize(
        self,
        fitness_fn: Callable[[List[float]], float],
        seed_chromosome: List[float] | None = None,
    ) -> GARunSummary:
        rng = random.Random(self.seed)
        pop: List[List[float]] = []
        if seed_chromosome is not None:
            pop.append(self._clip(seed_chromosome))
        while len(pop) < self.population_size:
            pop.append(self._random_chromosome(rng))

        history_best: List[float] = []
        history_mean: List[float] = []
        best_chrom = list(pop[0])
        best_fit = -1e9

        for gen in range(self.generations):
            fits = [fitness_fn(ind) for ind in pop]
            ranked_idx = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
            gen_best = fits[ranked_idx[0]]
            gen_mean = float(np.mean(fits))

            if gen_best > best_fit:
                best_fit = gen_best
                best_chrom = list(pop[ranked_idx[0]])

            history_best.append(round(best_fit, 4))
            history_mean.append(round(gen_mean, 4))

            # Elitism preservation
            next_pop: List[List[float]] = [list(pop[i]) for i in ranked_idx[: self.elitism]]
            gen_ratio = gen / max(self.generations - 1, 1)

            while len(next_pop) < self.population_size:
                p1 = self._tournament_select(pop, fits, rng)
                p2 = self._tournament_select(pop, fits, rng)
                c1, c2 = self._crossover(p1, p2, rng)
                c1 = self._mutate(c1, rng, gen_ratio)
                c2 = self._mutate(c2, rng, gen_ratio)
                next_pop.append(c1)
                if len(next_pop) < self.population_size:
                    next_pop.append(c2)

            pop = next_pop

        best_dict = {name: round(val, 4) for name, val in zip(PARAM_NAMES, best_chrom)}
        return GARunSummary(
            best_weights=best_dict,
            best_vector=best_chrom,
            best_fitness=round(best_fit, 4),
            history_best=history_best,
            history_mean=history_mean,
            generations=self.generations,
            population_size=self.population_size,
        )
