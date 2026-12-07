"""
3. Ant Colony Optimization - Parallel Machine Scheduling (Job Scheduling)
Schedules 18 print orders across 3 identical parallel machines to minimize
total tardiness (penalties for completions past strict due dates).
"""

import random

random.seed(42)

NUM_JOBS = 18
NUM_MACHINES = 3

# Fixed sample dataset: job_id -> (processing_time, due_date)
JOBS = {
    1:  (12, 22),
    2:  (18, 45),
    3:  (7,  10),
    4:  (15, 38),
    5:  (11, 28),
    6:  (20, 50),
    7:  (9,  24),
    8:  (14, 32),
    9:  (22, 55),
    10: (8,  14),
    11: (17, 42),
    12: (10, 26),
    13: (24, 60),
    14: (13, 35),
    15: (6,  16),
    16: (16, 40),
    17: (12, 30),
    18: (14, 34),
}


def calculate_tardiness(job_order):
    """Assign jobs greedily to the earliest available machine and compute total tardiness."""
    machine_loads = [0.0] * NUM_MACHINES
    total_tardiness = 0.0

    for job_id in job_order:
        proc_time, due_date = JOBS[job_id]
        earliest_idx = min(range(NUM_MACHINES), key=lambda m: machine_loads[m])
        machine_loads[earliest_idx] += proc_time
        completion_time = machine_loads[earliest_idx]
        total_tardiness += max(0.0, completion_time - due_date)

    return total_tardiness


def run_aco(num_ants=25, iterations=120, alpha=1.0, beta=2.5, evap_rate=0.25, q=100.0):
    job_ids = list(JOBS.keys())
    # Pheromone matrix indexed by job_id (0 represents start)
    pheromone = {i: {j: 1.0 for j in job_ids} for i in [0] + job_ids}

    best_order = None
    best_tardiness = float("inf")

    for _ in range(iterations):
        ant_solutions = []

        for _ in range(num_ants):
            unvisited = set(job_ids)
            current = 0
            order = []

            while unvisited:
                weights = []
                candidates = list(unvisited)
                for j in candidates:
                    tau = pheromone[current][j] ** alpha
                    # Heuristic: Earlier Due Date (EDD)
                    eta = (1.0 / (JOBS[j][1] + 1.0)) ** beta
                    weights.append(tau * eta)

                total_w = sum(weights)
                if total_w <= 0:
                    next_job = random.choice(candidates)
                else:
                    r = random.uniform(0, total_w)
                    cumulative = 0.0
                    next_job = candidates[-1]
                    for j, w in zip(candidates, weights):
                        cumulative += w
                        if cumulative >= r:
                            next_job = j
                            break

                order.append(next_job)
                unvisited.remove(next_job)
                current = next_job

            tardiness = calculate_tardiness(order)
            ant_solutions.append((order, tardiness))

            if tardiness < best_tardiness:
                best_tardiness = tardiness
                best_order = order[:]

        # Evaporate pheromones
        for i in pheromone:
            for j in pheromone[i]:
                pheromone[i][j] *= (1.0 - evap_rate)

        # Deposit pheromones
        for order, tardiness in ant_solutions:
            deposit = q / (1.0 + tardiness)
            prev = 0
            for j in order:
                pheromone[prev][j] += deposit
                prev = j

    return best_order, best_tardiness


if __name__ == "__main__":
    best_order, best_tardiness = run_aco()
    print("ANT COLONY OPTIMIZATION")
    print("-" * 31)
    print(f"Optimal Job Order: {best_order}")
    print(f"Total Tardiness: {best_tardiness:.1f}")
    print(f"Number of Jobs: {NUM_JOBS}")
    print(f"Number of Machines: {NUM_MACHINES}")
    print("Optimization Completed Successfully")