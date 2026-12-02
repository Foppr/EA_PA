from typing import Tuple 
import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
import ioh
from ioh import get_problem, logger, ProblemClass
from datetime import datetime
NOW = datetime.now().strftime('%d%h%H%M')

# Make results reproducible
np.random.seed(42)


def crossover(
        parent_1: np.ndarray,
        parent_2: np.ndarray,
        dimension: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Create two complementary offspring using 2-point crossover."""
    pt1, pt2 = sorted(np.random.choice(range(1, dimension), size=2, replace=False))
    child_1 = parent_1.copy()
    child_2 = parent_2.copy()
    child_1[pt1:pt2] = parent_2[pt1:pt2]
    child_2[pt1:pt2] = parent_1[pt1:pt2]
    return child_1, child_2


def mutation(individual: np.ndarray, rate: float) -> np.ndarray:
    """Apply standard bit mutation and return a new individual."""
    new_individual = individual.copy()
    decisions = [True, False]
    for i, bit in enumerate(new_individual):
        p = [rate, 1 - rate]
        flip = np.random.choice(decisions, p=p)
        if flip:
            if new_individual[i] == 0:
                new_individual[i] = 1
            else:
                new_individual[i] = 0

    return new_individual


def shifted_roulette_selection(
        parents: list[np.ndarray],
        parent_fitness: list[float],
) -> list[np.ndarray]:
    min_f = min(parent_fitness)
    shifted_fitness = [f - min_f for f in parent_fitness]
    total_f = sum(shifted_fitness)

    n_parents = len(parents)
    if total_f == 0:
        p = [1.0 / n_parents] * n_parents
    else:
        p = [f / total_f for f in shifted_fitness]

    # print(p)

    selected_indices = np.random.choice(n_parents, size=n_parents, p=p)
    return [parents[i].copy() for i in selected_indices]


def tournament_selection(
        parents: list[np.ndarray],
        parent_fitness: list[float],
        k=5
) -> list[np.ndarray]:
    mating_pool = []
    n = len(parents)
    while len(mating_pool) < n:
        indices = np.random.choice(n, size=k, replace=False)
        best_idx = max(indices, key=lambda idx: parent_fitness[idx])
        mating_pool.append(parents[best_idx].copy())

    return mating_pool


mating_selection = tournament_selection  # Edit mating selection function


def s3331261_s2995387_GA(problem: ioh.problem.PBO,
                         dimension,
                         budget=5000,
                         population_size=20,
                         mutation_rate=0.01,
                         crossover_rate=0.7,
                         n_elites=3,
                         k=5):
    parents = [
            np.random.randint(0, 2, size=dimension, dtype=int)
            for _ in range(population_size)
        ]

    # Evaluate the initial population and record its best individual.
    parent_fitness: list[float] = []
    best_fitness = -np.inf
    best_individual = None

    for individual in parents:
        fitness = float(problem(individual))
        # print(f'Fitness: {fitness}')
        parent_fitness.append(fitness)

        if fitness > best_fitness:
            best_fitness = fitness
            best_individual = individual.copy()

    # `problem.state.evaluations` counts the number of function evaluation automatically,
    # which is incremented by 1 whenever you call `problem(x)`.
    # You could also maintain a counter of function evaluations if you prefer.
    while problem.state.evaluations < budget:
        # Perform mutation rate decay to promote early exploration and late exploitation
        progress = problem.state.evaluations / budget
        min_rate = 1 / dimension
        current_mut_rate = (2.0 * mutation_rate) * (1 - progress) + min_rate * progress

        # please implement the mutation, crossover, selection here
        mating_pool = mating_selection(parents, parent_fitness, k=k)
        if len(mating_pool) != len(parents):
            raise ValueError("mating_selection must preserve the population size.")

        # The last generation may be smaller when little budget remains.
        n_offspring = min(population_size - n_elites, budget - problem.state.evaluations)
        offspring: list[np.ndarray] = []
        pair_index = 0

        while len(offspring) < n_offspring:
            first = (2 * pair_index) % population_size
            second = (first + 1) % population_size
            parent_1 = np.asarray(mating_pool[first], dtype=int).copy()
            parent_2 = np.asarray(mating_pool[second], dtype=int).copy()

            if np.random.random() < crossover_rate:
                child_1, child_2 = crossover(parent_1, parent_2, dimension)
            else:
                child_1, child_2 = parent_1.copy(), parent_2.copy()

            child_1 = mutation(np.asarray(child_1, dtype=int), current_mut_rate)
            child_2 = mutation(np.asarray(child_2, dtype=int), current_mut_rate)
            offspring.append(np.asarray(child_1, dtype=int))
            if len(offspring) < n_offspring:
                offspring.append(np.asarray(child_2, dtype=int))

            pair_index += 1

        offspring_fitness: list[float] = []

        # Clone / duplicate avoidance
        seen = {p.tobytes() for p in parents}
        for idx, individual in enumerate(offspring):
            while individual.tobytes() in seen:
                flip_pos = np.random.randint(0, dimension)
                individual[flip_pos] = 1 - individual[flip_pos]
            seen.add(individual.tobytes())
            offspring[idx] = individual

        for individual in offspring:
            fitness = float(problem(individual))
            offspring_fitness.append(fitness)

            if fitness > best_fitness:
                best_fitness = fitness
                best_individual = individual.copy()

        # if problem.state.evaluations % 1000 == 0:
        #     print(f'---- Eval {problem.state.evaluations}: best fitness {best_fitness} ----')

        # print(f'Offspring fitness: {offspring_fitness}')

        # Generational replacement. A shortened final generation is safe
        # because the evaluation budget is exhausted immediately afterward.

        elite_indices = np.argsort(parent_fitness)[-n_elites:]
        elites = [parents[i].copy() for i in elite_indices]
        elite_fitness = [parent_fitness[i] for i in elite_indices]

        parents = elites + offspring
        parent_fitness = elite_fitness + offspring_fitness
    return best_fitness


def create_problem(dimension: int, fid: int, k=5) -> Tuple[ioh.problem.PBO, ioh.logger.Analyzer]:
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.PBO)

    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    l = logger.Analyzer(
        root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
        folder_name=f"run_{NOW}",  # the folder name to which the raw performance data will be stored
        algorithm_name="genetic_algorithm",  # name of your algorithm
        algorithm_info="Practical assignment of the EA course",
    )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem, l


if __name__ == "__main__":
    pop_sizes = [20]
    mut_rates = [0.01]
    cross_rates = [0.3]
    n_elites = [2]
    ks = [8]

    for pop_size in pop_sizes:
        for mut_rate in mut_rates:
            for cross_rate in cross_rates:
                for n_elite in n_elites:
                    for k in ks:
                        # this how you run your algorithm with 20 repetitions/independent run
                        # create the LABS problem and the data logger
                        dim_f18 = 50
                        F18, _logger = create_problem(dimension=dim_f18, fid=18)
                        print(f'--- F18 ---')
                        total = 0
                        for run in range(20):
                            best = s3331261_s2995387_GA(F18, dim_f18,
                                                        population_size=pop_size,
                                                        mutation_rate=mut_rate,
                                                        crossover_rate=cross_rate,
                                                        n_elites=n_elite,
                                                        k=k
                                                        )
                            # print(f'Run: {run}: {best}')
                            total += best
                            F18.reset() # it is necessary to reset the problem after each independent run
                        _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder
                        avg = total / 20
                        print(f'F18 | best_y avg: {avg} | pop={pop_size} | mut={mut_rate} | cross={cross_rate} | n_elites={n_elite} | k={k}')

                        # create the N-Queens problem and the data logger
                        dim_f23 = 49
                        F23, _logger = create_problem(dimension=dim_f23, fid=23)
                        print(f'--- F23 ---')
                        total = 0
                        for run in range(20):
                            best = s3331261_s2995387_GA(F23, dim_f23,
                                                        population_size=pop_size,
                                                        mutation_rate=mut_rate,
                                                        crossover_rate=cross_rate,
                                                        n_elites=n_elite,
                                                        k=k
                                                        )
                            # print(f'Run: {run}: {best}')
                            total += best
                            F23.reset()
                        _logger.close()
                        avg = total / 20
                        print(f'F23 | best_y avg: {avg} | pop={pop_size} | mut={mut_rate} | cross={cross_rate} | n_elites={n_elite} | k={k}')
