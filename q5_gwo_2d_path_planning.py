"""
5. Grey Wolf Optimizer - 2D Grid with Dynamic Obstacles (Path Planning)
Computes a collision-free path on a 50x50 grid from (0, 0) to (49, 49) avoiding
15 static shelving units and 3 moving human workers with linear paths, minimizing
both path length and sharp turns.
"""

import numpy as np

np.random.seed(42)

START = np.array([0.0, 0.0])
DEST = np.array([49.0, 49.0])
NUM_WAYPOINTS = 5  # Internal waypoints (7 points total including start and destination)

# 15 static shelving unit centers (radius = 1.5)
STATIC_OBSTACLES = np.array([
    [8, 8], [12, 18], [16, 10], [20, 25], [24, 15],
    [28, 30], [32, 20], [10, 35], [18, 40], [26, 42],
    [35, 38], [40, 28], [42, 12], [15, 28], [30, 10],
], dtype=float)
OBSTACLE_RADIUS = 1.5

# 3 moving workers: (start_pos, velocity_vector)
MOVING_WORKERS = [
    (np.array([10.0, 20.0]), np.array([0.2, 0.0])),
    (np.array([25.0, 10.0]), np.array([0.0, 0.25])),
    (np.array([35.0, 45.0]), np.array([-0.15, -0.15])),
]
WORKER_RADIUS = 1.2


def path_objective(flat_waypoints):
    waypoints = flat_waypoints.reshape(NUM_WAYPOINTS, 2)
    full_path = np.vstack([START, waypoints, DEST])

    # Path length
    diffs = np.diff(full_path, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    total_length = float(np.sum(seg_lengths))

    # Turning cost (sum of angles between consecutive segments)
    turning_cost = 0.0
    for i in range(len(diffs) - 1):
        n1, n2 = seg_lengths[i], seg_lengths[i + 1]
        if n1 > 1e-6 and n2 > 1e-6:
            cos_angle = np.clip(np.dot(diffs[i], diffs[i + 1]) / (n1 * n2), -1.0, 1.0)
            turning_cost += float(np.arccos(cos_angle))

    # Collision penalties along sampled points
    collision_penalty = 0.0
    t_step = 0.0
    for i in range(len(full_path) - 1):
        for alpha in np.linspace(0.0, 1.0, 10):
            pt = (1.0 - alpha) * full_path[i] + alpha * full_path[i + 1]
            # Static obstacle check
            dists_static = np.linalg.norm(STATIC_OBSTACLES - pt, axis=1)
            if np.any(dists_static < OBSTACLE_RADIUS):
                collision_penalty += 500.0
            # Moving worker check
            for w_start, w_vel in MOVING_WORKERS:
                w_pos = w_start + w_vel * t_step
                if np.linalg.norm(pt - w_pos) < WORKER_RADIUS:
                    collision_penalty += 500.0
            t_step += 1.0

    return total_length + 2.0 * turning_cost + collision_penalty


def run_gwo(num_wolves=40, max_iter=200):
    dim = NUM_WAYPOINTS * 2
    wolves = np.random.uniform(0.0, 49.0, size=(num_wolves, dim))

    # Initialize sorted waypoints along diagonal with slight noise to aid convergence
    for w in range(num_wolves):
        t = np.linspace(0.15, 0.85, NUM_WAYPOINTS)
        base = np.column_stack([t * 49.0, t * 49.0]) + np.random.uniform(-12.0, 12.0, (NUM_WAYPOINTS, 2))
        wolves[w] = np.clip(base, 0.0, 49.0).flatten()

    alpha_pos = np.zeros(dim)
    alpha_score = float("inf")
    beta_pos = np.zeros(dim)
    beta_score = float("inf")
    delta_pos = np.zeros(dim)
    delta_score = float("inf")

    for iteration in range(max_iter):
        for i in range(num_wolves):
            wolves[i] = np.clip(wolves[i], 0.0, 49.0)
            fitness = path_objective(wolves[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, wolves[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, wolves[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, wolves[i].copy()

        a = 2.0 - iteration * (2.0 / max_iter)

        for i in range(num_wolves):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            a1, c1 = 2.0 * a * r1 - a, 2.0 * r2
            x1 = alpha_pos - a1 * np.abs(c1 * alpha_pos - wolves[i])

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            a2, c2 = 2.0 * a * r1 - a, 2.0 * r2
            x2 = beta_pos - a2 * np.abs(c2 * beta_pos - wolves[i])

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            a3, c3 = 2.0 * a * r1 - a, 2.0 * r2
            x3 = delta_pos - a3 * np.abs(c3 * delta_pos - wolves[i])

            wolves[i] = np.clip((x1 + x2 + x3) / 3.0, 0.0, 49.0)

    best_path = np.vstack([START, alpha_pos.reshape(NUM_WAYPOINTS, 2), DEST])
    return best_path, alpha_score


if __name__ == "__main__":
    path, obj_val = run_gwo()
    print("GREY WOLF OPTIMIZER")
    print("-" * 39)
    print("Optimized Path Coordinates:")
    for idx, pt in enumerate(path):
        print(f"Point {idx}: ({pt[0]:.2f}, {pt[1]:.2f})")
    print("-" * 39)
    print(f"Path Objective Value: {obj_val:.2f}")
    print(f"Starting Point: {START}")
    print(f"Destination: {DEST}")
    print(f"Number of Obstacles: {len(STATIC_OBSTACLES)}")
    print(f"Number of Moving Workers: {len(MOVING_WORKERS)}")
    print("Optimization Completed")