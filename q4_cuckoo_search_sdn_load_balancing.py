"""
4. Cuckoo Search - Software-Defined Network (SDN) Load Balancing (Network Optimization)
Optimizes traffic routing splits across 10 routers and 20 active data flows
to minimize overall link congestion while keeping critical-flow end-to-end delay
below 50 ms.
"""

import math
import numpy as np

np.random.seed(42)

NUM_ROUTERS = 10
NUM_FLOWS = 20
MAX_ALLOWED_DELAY = 50.0  # ms

# Fixed sample network parameters on a 10-router ring topology
FLOW_DEMANDS = np.array([
    18.0, 24.0, 15.0, 30.0, 12.0, 26.0, 21.0, 19.0, 14.0, 28.0,
    22.0, 16.0, 25.0, 17.0, 29.0, 20.0, 13.0, 23.0, 27.0, 15.0,
])
FLOW_SRC = np.array([i % NUM_ROUTERS for i in range(NUM_FLOWS)])
FLOW_DST = np.array([(i + 3 + (i % 4)) % NUM_ROUTERS for i in range(NUM_FLOWS)])
IS_CRITICAL = np.array([i % 2 == 0 for i in range(NUM_FLOWS)])
LINK_CAPACITY = np.full(NUM_ROUTERS, 280.0)


def ring_links(src, dst, clockwise=True):
    links = []
    curr = src
    step = 1 if clockwise else -1
    while curr != dst:
        nxt = (curr + step) % NUM_ROUTERS
        link_idx = curr if clockwise else nxt
        links.append(link_idx)
        curr = nxt
    return links


CW_LINKS = [ring_links(s, d, True) for s, d in zip(FLOW_SRC, FLOW_DST)]
CCW_LINKS = [ring_links(s, d, False) for s, d in zip(FLOW_SRC, FLOW_DST)]


def evaluate_splits(splits):
    """Compute congestion objective, max critical-flow delay (ms), and max link utilization."""
    splits = np.clip(splits, 0.0, 1.0)
    link_load = np.zeros(NUM_ROUTERS)

    for f in range(NUM_FLOWS):
        cw_share = splits[f] * FLOW_DEMANDS[f]
        ccw_share = (1.0 - splits[f]) * FLOW_DEMANDS[f]
        for l in CW_LINKS[f]:
            link_load[l] += cw_share
        for l in CCW_LINKS[f]:
            link_load[l] += ccw_share

    util = link_load / LINK_CAPACITY
    max_util = float(np.max(util))
    congestion = float(np.sum(np.square(util)))

    # Link delay model (ms): base propagation 1.0 ms + queueing delay
    link_delay = 1.0 + 1.0 / np.maximum(0.1, 1.0 - np.minimum(util, 0.95))

    max_crit_delay = 0.0
    for f in range(NUM_FLOWS):
        if IS_CRITICAL[f]:
            d_cw = sum(link_delay[l] for l in CW_LINKS[f])
            d_ccw = sum(link_delay[l] for l in CCW_LINKS[f])
            flow_delay = max(d_cw if splits[f] > 0.01 else 0.0, d_ccw if splits[f] < 0.99 else 0.0)
            max_crit_delay = max(max_crit_delay, flow_delay)

    penalty = max(0.0, max_crit_delay - MAX_ALLOWED_DELAY) * 10.0
    return congestion + penalty, congestion, max_crit_delay, max_util


def levy_flight(dim, beta=1.5):
    sigma = (
        math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
    ) ** (1 / beta)
    u = np.random.normal(0, sigma, size=dim)
    v = np.random.normal(0, 1, size=dim)
    return u / (np.abs(v) ** (1 / beta))


def run_cuckoo_search(n_nests=30, max_iter=300, pa=0.25):
    nests = np.random.uniform(0.0, 1.0, size=(n_nests, NUM_FLOWS))
    fitness_vals = np.array([evaluate_splits(n)[0] for n in nests])

    best_idx = int(np.argmin(fitness_vals))
    best_nest = nests[best_idx].copy()
    best_fit = fitness_vals[best_idx]

    for _ in range(max_iter):
        for i in range(n_nests):
            step = 0.05 * levy_flight(NUM_FLOWS) * (nests[i] - best_nest)
            candidate = np.clip(nests[i] + step, 0.0, 1.0)
            cand_fit = evaluate_splits(candidate)[0]

            j = np.random.randint(0, n_nests)
            if cand_fit < fitness_vals[j]:
                nests[j] = candidate
                fitness_vals[j] = cand_fit

        # Abandon fraction pa of worst nests
        num_abandon = int(pa * n_nests)
        worst_indices = np.argsort(fitness_vals)[-num_abandon:]
        for idx in worst_indices:
            nests[idx] = np.random.uniform(0.0, 1.0, size=NUM_FLOWS)
            fitness_vals[idx] = evaluate_splits(nests[idx])[0]

        cur_best_idx = int(np.argmin(fitness_vals))
        if fitness_vals[cur_best_idx] < best_fit:
            best_fit = fitness_vals[cur_best_idx]
            best_nest = nests[cur_best_idx].copy()

    _, congestion, max_delay, max_util = evaluate_splits(best_nest)
    return best_nest, congestion, max_delay, max_util


if __name__ == "__main__":
    splits, congestion, max_delay, max_util = run_cuckoo_search()
    print("CUCKOO SEARCH - SDN LOAD BALANCING")
    print("-" * 43)
    print("Optimal Traffic Splits:")
    for i, s in enumerate(splits, start=1):
        cw = s * 100.0
        ccw = (1.0 - s) * 100.0
        print(f"Flow {i}: {cw:.2f}% Clockwise, {ccw:.2f}% Counterclockwise")
    print("-" * 43)
    print(f"Congestion Objective: {congestion:.4f}")
    print(f"Maximum Critical Flow Delay: {max_delay:.1f} ms")
    print(f"Maximum Link Utilization: {max_util:.3f}")
    status = "Satisfied" if max_delay <= MAX_ALLOWED_DELAY else "Violated"
    print(f"Delay Constraint: {status}")