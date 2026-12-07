"""
7. Gene Expression Algorithm - Smart Home Demand-Side Management (Energy Optimization)
Schedules 15 shiftable smart appliances over a 24-hour Time-of-Use (ToU)
electricity pricing horizon to minimize the daily electricity bill while keeping
peak hourly load below 8 kW and respecting user comfort windows.
"""

import random

random.seed(42)

PEAK_LIMIT_KW = 8.0

# 24-hour Time-of-Use (ToU) electricity prices (Rs./kWh)
TOU_PRICES = [
    4.0, 4.0, 4.0, 4.0, 4.5, 5.0,
    6.5, 7.5, 8.0, 8.5, 8.5, 8.0,
    7.5, 7.0, 7.0, 7.5, 8.5, 10.0,
    11.0, 11.0, 10.0, 8.0, 6.0, 4.5,
]

# 15 shiftable appliances: (name, power_kw, duration_hrs, earliest_start, latest_start)
APPLIANCES = [
    ("Appliance-1",  1.8, 2, 0,  6),
    ("Appliance-2",  2.0, 2, 0,  7),
    ("Appliance-3",  1.2, 1, 5,  10),
    ("Appliance-4",  1.5, 2, 7,  14),
    ("Appliance-5",  1.4, 2, 0,  8),
    ("Appliance-6",  0.9, 1, 4,  11),
    ("Appliance-7",  1.6, 2, 9,  16),
    ("Appliance-8",  1.1, 1, 0,  9),
    ("Appliance-9",  1.3, 2, 5,  12),
    ("Appliance-10", 2.2, 1, 18, 23),
    ("Appliance-11", 1.7, 2, 0,  7),
    ("Appliance-12", 1.0, 1, 10, 16),
    ("Appliance-13", 1.5, 2, 4,  11),
    ("Appliance-14", 0.8, 1, 3,  10),
    ("Appliance-15", 1.9, 2, 7,  15),
]


def express_schedule(chromosome):
    """Express gene values into valid start hours and compute bill + peak load."""
    hourly_load = [0.0] * 24
    start_hours = []

    for gene, (_, power, duration, earliest, latest) in zip(chromosome, APPLIANCES):
        start_hr = max(earliest, min(latest, gene))
        start_hours.append(start_hr)
        for h in range(start_hr, min(24, start_hr + duration)):
            hourly_load[h] += power

    daily_bill = sum(hourly_load[h] * TOU_PRICES[h] for h in range(24))
    peak_load = max(hourly_load)
    return start_hours, daily_bill, peak_load


def fitness(chromosome):
    _, bill, peak_load = express_schedule(chromosome)
    penalty = max(0.0, peak_load - PEAK_LIMIT_KW) * 500.0
    return bill + penalty


def random_chromosome():
    return [random.randint(e, l) for _, _, _, e, l in APPLIANCES]


def run_gea(pop_size=60, generations=200):
    population = [random_chromosome() for _ in range(pop_size)]

    for _ in range(generations):
        population.sort(key=fitness)
        elite_count = max(2, pop_size // 10)
        new_pop = [ind[:] for ind in population[:elite_count]]

        while len(new_pop) < pop_size:
            p1 = min(random.sample(population[:pop_size // 2], 3), key=fitness)
            p2 = min(random.sample(population[:pop_size // 2], 3), key=fitness)

            cut = random.randint(1, len(APPLIANCES) - 1)
            child = p1[:cut] + p2[cut:]

            # Gene mutation
            for idx, (_, _, _, e, l) in enumerate(APPLIANCES):
                if random.random() < 0.12:
                    child[idx] = random.randint(e, l)

            new_pop.append(child)

        population = new_pop

    best_chrom = min(population, key=fitness)
    return express_schedule(best_chrom)


if __name__ == "__main__":
    starts, bill, peak = run_gea()
    print("GENE EXPRESSION ALGORITHM")
    print("-" * 35)
    print("OPTIMAL APPLIANCE SCHEDULE")
    for (name, _, duration, _, _), start_hr in zip(APPLIANCES, starts):
        print(f"{name}: Start Hour = {start_hr}, Duration = {duration} hour(s)")
    print("-" * 35)
    print(f"Daily Electricity Bill: Rs.{bill:.2f}")
    print(f"Maximum Peak Load: {peak:.2f} kW")
    print(f"Peak Load Limit: {PEAK_LIMIT_KW:.1f} kW")
    status = "Satisfied" if peak <= PEAK_LIMIT_KW else "Violated"
    print(f"Peak Constraint: {status}")