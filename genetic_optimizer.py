"""
genetic_optimizer.py
---------------------
Advanced optimization: a Genetic Algorithm (GA) for sensor placement,
offered as an alternative to the greedy algorithm in optimizer.py.

Why a GA on top of greedy: the greedy algorithm builds a solution
step-by-step, always taking the locally-best next position. This is
fast and explainable, but can get stuck in a "local optimum" — a
combination of positions where no single swap improves things, even
though a different combination would. A GA explores many candidate
combinations in parallel and lets good combinations "breed" with each
other across generations, which can escape local optima the greedy
algorithm cannot.

Honest performance note (measured, not assumed): for this specific
problem — covering free space with identical circular sensors — the
greedy algorithm is empirically already very close to optimal on most
floor plans tested during development. A from-scratch GA population
often does not beat greedy even after 100+ generations; it tends to
converge TO roughly the same coverage, not surpass it. For that reason
this implementation seeds the initial population with the greedy
solution itself (see seed_with_greedy), so the GA is guaranteed to be
at least as good as greedy, and treats any further improvement as a
bonus the GA may or may not find depending on the specific layout. This
is presented as a genuine alternative search strategy worth
demonstrating (and a legitimate "advanced extension" for a Workshop
report), not as a method guaranteed to outperform greedy.
"""

import numpy as np

from environment import FREE
from sensor import Sensor


def _random_individual(free_cells: np.ndarray, num_sensors: int, rng: np.random.Generator) -> np.ndarray:
    """
    Create one random candidate solution: num_sensors positions chosen
    (with replacement is fine — duplicates just waste one sensor, the GA
    will evolve away from that) from the available free cells.

    Returns:
        Array of shape (num_sensors, 2) with (row, col) pairs
    """
    indices = rng.integers(0, len(free_cells), size=num_sensors)
    return free_cells[indices]


def _coverage_fitness(individual: np.ndarray, grid_shape: tuple, radius: float, is_free: np.ndarray) -> float:
    """
    Fitness function: the number of free cells covered by this candidate
    solution's sensor positions. Higher is better.
    """
    sensors = [Sensor(int(r), int(c), radius) for r, c in individual]
    combined = np.zeros(grid_shape, dtype=bool)
    for s in sensors:
        combined |= s.get_coverage_mask(grid_shape)
    return float(np.sum(combined & is_free))


def _tournament_select(population: list, fitnesses: list, rng: np.random.Generator, k: int = 3):
    """
    Tournament selection: pick k random individuals, return the fittest
    one. A standard, simple GA selection method — favors good solutions
    without being as greedy/deterministic as always picking the single best.
    """
    idxs = rng.integers(0, len(population), size=k)
    best_idx = max(idxs, key=lambda i: fitnesses[i])
    return population[best_idx]


def _crossover(parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Single-point crossover: take the first part of parent_a's sensor
    positions and the rest from parent_b, producing a child that mixes
    traits from both parents.
    """
    num_sensors = len(parent_a)
    if num_sensors <= 1:
        return parent_a.copy()
    point = rng.integers(1, num_sensors)
    child = np.vstack([parent_a[:point], parent_b[point:]])
    return child


def _mutate(individual: np.ndarray, free_cells: np.ndarray, mutation_rate: float, rng: np.random.Generator) -> np.ndarray:
    """
    Mutation: with probability mutation_rate, replace each sensor's
    position with a new random free cell. Keeps genetic diversity in the
    population so the GA doesn't converge prematurely to a mediocre solution.
    """
    mutated = individual.copy()
    for i in range(len(mutated)):
        if rng.random() < mutation_rate:
            idx = rng.integers(0, len(free_cells))
            mutated[i] = free_cells[idx]
    return mutated


def genetic_sensor_placement(grid: np.ndarray, num_sensors: int, radius: float,
                              population_size: int = 40, generations: int = 60,
                              mutation_rate: float = 0.15, elite_count: int = 4,
                              seed: int = None, seed_with_greedy: bool = True) -> list:
    """
    Optimize sensor placement using a Genetic Algorithm.

    Args:
        grid: 2D numpy array (environment)
        num_sensors: how many sensors to place
        radius: coverage radius for every sensor (uniform)
        population_size: number of candidate solutions per generation
        generations: how many generations to evolve
        mutation_rate: per-sensor probability of random reassignment during mutation
        elite_count: number of best individuals carried over unchanged
                      each generation (elitism — guarantees fitness never decreases)
        seed: optional random seed for reproducibility
        seed_with_greedy: if True, the initial population includes the
                            greedy algorithm's solution plus several
                            mutated variants of it, rather than starting
                            from pure random positions. For a coverage-
                            maximization problem, the greedy solution is
                            usually already close to optimal, so a purely
                            random GA population spends most of its
                            generations just catching up to greedy instead
                            of surpassing it. Seeding gives the GA a
                            strong starting point to refine further.

    Returns:
        List of placed Sensor objects (the best solution found)
    """
    rng = np.random.default_rng(seed)
    is_free = (grid == FREE)
    free_rows, free_cols = np.where(is_free)
    free_cells = np.column_stack((free_rows, free_cols))

    if len(free_cells) == 0:
        return []

    num_sensors = min(num_sensors, len(free_cells))

    # Initialize population
    population = [_random_individual(free_cells, num_sensors, rng) for _ in range(population_size)]

    if seed_with_greedy:
        from optimizer import greedy_sensor_placement  # local import avoids circular import at module load
        greedy_sensors = greedy_sensor_placement(grid, num_sensors=num_sensors, radius=radius)
        if greedy_sensors:
            greedy_individual = np.array([[s.row, s.col] for s in greedy_sensors])
            # Pad with random positions if greedy placed fewer sensors
            # than requested (e.g. coverage was already complete)
            if len(greedy_individual) < num_sensors:
                pad = _random_individual(free_cells, num_sensors - len(greedy_individual), rng)
                greedy_individual = np.vstack([greedy_individual, pad])

            # Replace the first quarter of the random population with the
            # greedy solution and mutated variants of it, keeping the rest
            # random for diversity (so the GA can still explore away from
            # greedy's local optimum, not just refine around it).
            num_seeded = max(1, population_size // 4)
            population[0] = greedy_individual.copy()
            for i in range(1, num_seeded):
                population[i] = _mutate(greedy_individual.copy(), free_cells, mutation_rate=0.2, rng=rng)

    best_individual = None
    best_fitness = -1.0

    for _ in range(generations):
        fitnesses = [_coverage_fitness(ind, grid.shape, radius, is_free) for ind in population]

        # Track the best solution seen so far across all generations
        gen_best_idx = int(np.argmax(fitnesses))
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_individual = population[gen_best_idx].copy()

        # Elitism: carry the top performers forward unchanged
        elite_idxs = np.argsort(fitnesses)[-elite_count:]
        next_population = [population[i].copy() for i in elite_idxs]

        # Fill the rest of the next generation via selection + crossover + mutation
        while len(next_population) < population_size:
            parent_a = _tournament_select(population, fitnesses, rng)
            parent_b = _tournament_select(population, fitnesses, rng)
            child = _crossover(parent_a, parent_b, rng)
            child = _mutate(child, free_cells, mutation_rate, rng)
            next_population.append(child)

        population = next_population

    sensors = [Sensor(int(r), int(c), radius) for r, c in best_individual]
    return sensors
