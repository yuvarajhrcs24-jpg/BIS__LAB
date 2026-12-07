"""
6. Parallel Cellular Algorithm - Multimodal Unconstrained Minimization (Function Optimization)
Searches for the global minimum of the 10-dimensional Rastrigin function within
[-5.12, 5.12]^10 using a 10x10 cellular grid and a strict budget of 5,000
function evaluations.
"""

import numpy as np

np.random.seed(42)

GRID_ROWS = 10
GRID_COLS = 10
DIMENSIONS = 10
LOW, HIGH = -5.12, 5.12
MAX_EVALUATIONS = 5000
TARGET_TOLERANCE = 1e-4


def rastrigin(x):
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def get_moore_neighbors(r, c):
    neighbors = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbors.append(((r + dr) % GRID_ROWS, (c + dc) % GRID_COLS))
    return neighbors


def run_parallel_cellular():
    pop = np.random.uniform(LOW, HIGH, size=(GRID_ROWS, GRID_COLS, DIMENSIONS))
    fitness = np.zeros((GRID_ROWS, GRID_COLS))
    eval_count = 0

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            fitness[r, c] = rastrigin(pop[r, c])
            eval_count += 1

    while eval_count < MAX_EVALUATIONS:
        new_pop = pop.copy()
        new_fitness = fitness.copy()

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if eval_count >= MAX_EVALUATIONS:
                    break

                neighbors = get_moore_neighbors(r, c)
                best_nr, best_nc = min(neighbors, key=lambda rc: fitness[rc[0], rc[1]])
                partner_r, partner_c = neighbors[np.random.randint(len(neighbors))]

                # Uniform crossover + Gaussian mutation
                mask = np.random.rand(DIMENSIONS) < 0.5
                child = np.where(mask, pop[best_nr, best_nc], pop[partner_r, partner_c])

                mut_mask = np.random.rand(DIMENSIONS) < 0.2
                child = child + mut_mask * np.random.normal(0.0, 0.25, size=DIMENSIONS)
                child = np.clip(child, LOW, HIGH)

                child_fit = rastrigin(child)
                eval_count += 1

                if child_fit < fitness[r, c]:
                    new_pop[r, c] = child
                    new_fitness[r, c] = child_fit

            if eval_count >= MAX_EVALUATIONS:
                break

        pop = new_pop
        fitness = new_fitness

    best_idx = np.unravel_index(np.argmin(fitness), fitness.shape)
    best_vector = pop[best_idx]
    best_value = float(fitness[best_idx])
    return best_vector, best_value, eval_count


if __name__ == "__main__":
    best_vec, best_val, evals = run_parallel_cellular()
    print("PARALLEL CELLULAR ALGORITHM")
    print("-" * 35)
    print("Best Solution Vector:")
    print([round(float(v), 4) for v in best_vec])
    print("-" * 35)
    print(f"Minimum Function Value: {best_val:.5f}")
    print(f"Function Evaluations: {evals}")
    print(f"Maximum Evaluations: {MAX_EVALUATIONS}")
    achieved = "YES" if best_val <= TARGET_TOLERANCE else "NO"
    print(f"Target Value <= {TARGET_TOLERANCE}: {achieved}")
    print("Optimization Completed")