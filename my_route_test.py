"""
Guntur Logistics - Travelling Salesman Problem (TSP)
Solved using BQPhy Quantum-Inspired Optimization
"""

import bqphy.BQPhy_Optimiser as qea
import numpy as np

print("=" * 60)
print("  BQPhy: Guntur Logistics Route Optimization (TSP)")
print("=" * 60)

# ── 1. Distance Matrix (4 locations in Guntur) ──────────────────
#        Loc0  Loc1  Loc2  Loc3
DISTANCE = np.array([
    [0,  5,  8, 12],   # from Loc0
    [5,  0,  4, 15],   # from Loc1
    [8,  4,  0,  7],   # from Loc2
    [12, 15,  7,  0],  # from Loc3
], dtype=np.float64)

NUM_CITIES = DISTANCE.shape[0]

# ── 2. Fitness Function (vectorised — BQPhy passes whole population) ─
def guntur_route_evaluator(x):
    """
    x : ndarray of shape (population_size, NUM_CITIES)
        Each row is a permutation of city indices [0..3]
    Returns:
        fitness : ndarray of shape (population_size,)
                  Total route distance (lower = better)
    """
    pop_size = x.shape[0]
    fitness = np.zeros(pop_size, dtype=np.float64)

    for i in range(pop_size):
        path = x[i].astype(int)
        total = 0.0
        for j in range(len(path) - 1):
            total += DISTANCE[path[j], path[j + 1]]
        total += DISTANCE[path[-1], path[0]]   # return to start
        fitness[i] = total

    return fitness

# ── 3. Optimizer Configuration ───────────────────────────────────
config = {
    "typeOfOptimisation": "PERMUTATION",   # TSP = permutation problem
    "designVariables": NUM_CITIES,          # 4 cities
    "numPopulation": 50,
    "maxGeneration": 200,
    "deltaTheta": 0.05,
    "outputFilePath": "guntur_tsp_results",
    "generationLogging": "noLogging",
}

# ── 4. Run Optimization ──────────────────────────────────────────
print("\n Initializing BQPhy optimizer...")
optimizer = qea.BQPhy_OPTIMISER()
optimizer.initialize(config)
optimizer.model(guntur_route_evaluator)

print(" Running Quantum-Inspired TSP Optimization...")
optimizer.runOptimization()

# ── 5. Results ───────────────────────────────────────────────────
best_solution, best_fitness = optimizer.getBestDesign()

print("\n" + "=" * 60)
print("  RESULTS")
print("=" * 60)

route = best_solution.astype(int).tolist()
route_str = " → ".join(f"Loc{c}" for c in route) + f" → Loc{route[0]}"
print(f"  Best Route    : {route_str}")
print(f"  Total Distance: {best_fitness[-1]:.2f} km")

# Verify manually
manual_dist = sum(DISTANCE[route[j], route[j+1]] for j in range(len(route)-1))
manual_dist += DISTANCE[route[-1], route[0]]
print(f"  Verified Dist : {manual_dist:.2f} km")

# Brute-force check all permutations (only 4! = 24)
from itertools import permutations
best_brute, best_brute_dist = None, float("inf")
for perm in permutations(range(NUM_CITIES)):
    d = sum(DISTANCE[perm[j], perm[j+1]] for j in range(NUM_CITIES - 1))
    d += DISTANCE[perm[-1], perm[0]]
    if d < best_brute_dist:
        best_brute_dist = d
        best_brute = perm

brute_str = " → ".join(f"Loc{c}" for c in best_brute) + f" → Loc{best_brute[0]}"
print(f"\n  Optimal Route : {brute_str}")
print(f"  Optimal Dist  : {best_brute_dist:.2f} km")

gap = best_fitness[-1] - best_brute_dist
quality = "OPTIMAL ✅" if gap < 0.01 else f"Gap: +{gap:.2f} km"
print(f"  Solution      : {quality}")

optimizer.writeCSV()
print(f"\n  Results saved to: guntur_tsp_results/")
print("=" * 60)