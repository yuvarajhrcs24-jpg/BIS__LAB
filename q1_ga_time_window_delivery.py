"""
1. Genetic Algorithm - Time-Window Delivery (Route Optimization)
Minimizes total travel distance for 15 customer locations starting from and
returning to a central depot, subject to time-window constraints and a 500 kg
maximum vehicle capacity.
"""

import math
import random

random.seed(42)

NUM_CUSTOMERS = 15
MAX_CAPACITY = 500  # kg
DEPOT = (2.5, 2.5)

# Fixed sample dataset: (x, y) in km, demand (kg), time_window (start_min, end_min) from 9:00 AM
CUSTOMERS = {
    1:  ((1.2, 4.1), 28, (0, 120)),
    2:  ((1.8, 4.8), 22, (10, 130)),
    3:  ((4.2, 1.5), 31, (20, 150)),
    4:  ((3.6, 4.2), 25, (0, 110)),
    5:  ((4.5, 3.8), 19, (15, 135)),
    6:  ((2.9, 5.1), 34, (10, 140)),
    7:  ((2.8, 2.9), 26, (0, 90)),
    8:  ((4.1, 4.7), 21, (15, 145)),
    9:  ((2.1, 1.1), 29, (30, 180)),
    10: ((3.4, 0.9), 24, (25, 175)),
    11: ((0.8, 3.3), 30, (10, 150)),
    12: ((1.5, 1.9), 27, (20, 160)),
    13: ((2.0, 4.4), 23, (10, 135)),
    14: ((3.1, 3.4), 32, (0, 100)),
    15: ((3.8, 3.9), 26, (5, 115)),
}


def euclidean_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def evaluate_route(route, speed_km_per_min=0.5):
    """Calculate total distance, total lateness (minutes), and total load (kg)."""
    total_dist = 0.0
    total_lateness = 0.0
    total_load = sum(CUSTOMERS[c][1] for c in route)

    current_pos = DEPOT
    current_time = 0.0

    for cust_id in route:
        pos, _, (tw_start, tw_end) = CUSTOMERS[cust_id]
        dist = euclidean_distance(current_pos, pos)
        total_dist += dist
        arrival_time = current_time + dist / speed_km_per_min

        if arrival_time < tw_start:
            arrival_time = tw_start
        elif arrival_time > tw_end:
            total_lateness += arrival_time - tw_end

        current_time = arrival_time + 2.0  # 2-minute service time
        current_pos = pos

    total_dist += euclidean_distance(current_pos, DEPOT)
    return total_dist, total_lateness, total_load


def fitness(route):
    dist, lateness, load = evaluate_route(route)
    capacity_penalty = max(0, load - MAX_CAPACITY) * 100.0
    lateness_penalty = lateness * 10.0
    return dist + lateness_penalty + capacity_penalty


def ordered_crossover(parent1, parent2):
    size = len(parent1)
    a, b = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[a:b + 1] = parent1[a:b + 1]
    p2_items = [item for item in parent2 if item not in child]
    idx = 0
    for i in range(size):
        if child[i] is None:
            child[i] = p2_items[idx]
            idx += 1
    return child


def swap_mutation(route, mutation_rate=0.2):
    mutated = route[:]
    if random.random() < mutation_rate:
        i, j = random.sample(range(len(mutated)), 2)
        mutated[i], mutated[j] = mutated[j], mutated[i]
    return mutated


def run_genetic_algorithm(pop_size=80, generations=250):
    base_route = list(CUSTOMERS.keys())
    population = [random.sample(base_route, len(base_route)) for _ in range(pop_size)]

    best_route = min(population, key=fitness)

    for _ in range(generations):
        population.sort(key=fitness)
        if fitness(population[0]) < fitness(best_route):
            best_route = population[0][:]

        # Elitism: preserve top 10%
        elite_count = max(2, pop_size // 10)
        new_population = [ind[:] for ind in population[:elite_count]]

        while len(new_population) < pop_size:
            p1 = min(random.sample(population[:pop_size // 2], 3), key=fitness)
            p2 = min(random.sample(population[:pop_size // 2], 3), key=fitness)
            child = ordered_crossover(p1, p2)
            child = swap_mutation(child)
            new_population.append(child)

        population = new_population

    best_route = min(population, key=fitness)
    dist, lateness, load = evaluate_route(best_route)
    return best_route, dist, lateness, load


if __name__ == "__main__":
    route, total_dist, lateness, load = run_genetic_algorithm()
    print("GENETIC ALGORITHM - DELIVERY ROUTE OPTIMIZATION")
    print("-" * 47)
    print(f"Optimal Delivery Route: {route}")
    print(f"Total Distance: {total_dist:.2f} km")
    print(f"Total Delivery Lateness: {int(round(lateness))} minutes")
    print(f"Total Vehicle Load: {load} kg")
    print(f"Vehicle Capacity: {MAX_CAPACITY} kg")
    status = "Satisfied" if load <= MAX_CAPACITY and lateness == 0 else "Violated"
    print(f"Capacity Constraint: {status}")