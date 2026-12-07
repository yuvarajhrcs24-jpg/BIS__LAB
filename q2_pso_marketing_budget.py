"""
2. Particle Swarm Optimization - Marketing Budget Optimization (Resource Allocation)
Allocates a $100,000 marketing budget across 8 digital advertising channels
with diminishing returns, minimum spend thresholds, and per-channel caps.
"""

import numpy as np

np.random.seed(42)

TOTAL_BUDGET = 100000.0
NUM_CHANNELS = 8

# Fixed sample channel parameters:
# alpha: conversion scaling factor, beta: diminishing returns exponent,
# min_spend, max_spend
ALPHA = np.array([152.0, 134.0, 118.0, 155.0, 135.0, 112.0, 138.0, 124.0])
BETA = np.array([0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62])
MIN_SPEND = np.full(NUM_CHANNELS, 5000.0)
MAX_SPEND = np.array([25000.0, 22000.0, 20000.0, 25000.0, 22000.0, 20000.0, 22000.0, 20000.0])


def repair_allocation(alloc):
    """Project allocation onto feasible box bounds and exact total budget."""
    alloc = np.clip(alloc, MIN_SPEND, MAX_SPEND)
    for _ in range(20):
        diff = TOTAL_BUDGET - np.sum(alloc)
        if abs(diff) < 1e-6:
            break
        if diff > 0:
            room = MAX_SPEND - alloc
            weights = np.where(room > 0, room, 0.0)
        else:
            room = alloc - MIN_SPEND
            weights = np.where(room > 0, room, 0.0)
        total_weight = np.sum(weights)
        if total_weight <= 1e-9:
            break
        alloc = np.clip(alloc + diff * (weights / total_weight), MIN_SPEND, MAX_SPEND)
    return alloc


def projected_conversions(alloc):
    return float(np.sum(ALPHA * np.power(alloc, BETA)))


def run_pso(num_particles=50, max_iter=300, w=0.72, c1=1.49, c2=1.49):
    positions = np.array([
        repair_allocation(np.random.uniform(MIN_SPEND, MAX_SPEND))
        for _ in range(num_particles)
    ])
    velocities = np.random.uniform(-1000.0, 1000.0, size=(num_particles, NUM_CHANNELS))

    pbest_pos = positions.copy()
    pbest_val = np.array([projected_conversions(p) for p in positions])

    gbest_idx = int(np.argmax(pbest_val))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    for _ in range(max_iter):
        r1 = np.random.rand(num_particles, NUM_CHANNELS)
        r2 = np.random.rand(num_particles, NUM_CHANNELS)

        velocities = (
            w * velocities
            + c1 * r1 * (pbest_pos - positions)
            + c2 * r2 * (gbest_pos - positions)
        )
        positions = np.array([repair_allocation(p + v) for p, v in zip(positions, velocities)])

        scores = np.array([projected_conversions(p) for p in positions])
        improved = scores > pbest_val
        pbest_pos[improved] = positions[improved]
        pbest_val[improved] = scores[improved]

        best_idx = int(np.argmax(pbest_val))
        if pbest_val[best_idx] > gbest_val:
            gbest_val = pbest_val[best_idx]
            gbest_pos = pbest_pos[best_idx].copy()

    return gbest_pos, gbest_val


if __name__ == "__main__":
    best_alloc, best_conv = run_pso()
    print("PARTICLE SWARM OPTIMIZATION")
    print("-" * 41)
    for i, amount in enumerate(best_alloc, start=1):
        print(f"Channel {i}: ${amount:.2f}")
    print("-" * 41)
    print(f"Total Budget: ${TOTAL_BUDGET:.2f}")
    print(f"Total Allocated: ${np.sum(best_alloc):.2f}")
    print(f"Projected Conversions: {best_conv:.2f}")
    satisfied = (
        abs(np.sum(best_alloc) - TOTAL_BUDGET) < 1e-2
        and np.all(best_alloc >= MIN_SPEND - 1e-6)
        and np.all(best_alloc <= MAX_SPEND + 1e-6)
    )
    print(f"Budget Constraint: {'Satisfied' if satisfied else 'Violated'}")