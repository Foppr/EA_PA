import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass

MU = 15
LAMBDA = 100
# To make the results reproducible 
np.random.seed(42)

def studentnumber1_studentnumber2_ES(problem, sigma_start=1):
    sigma_min = 1e-10
    dimension = problem.meta_data.n_variables
    budget = 10000 * dimension
    parents = np.random.uniform(-5,5,size=(MU, dimension))
    tau_ = 1/np.sqrt(2*dimension)
    tau = 1/np.sqrt(2 * np.sqrt(dimension))
    sigmas = np.full((MU, dimension), sigma_start)
    parent_fitness = np.array([problem(x) for x in parents])
    while problem.state.evaluations < budget:
        offspring_x = []
        offspring_sigma = []
        remaining = budget - problem.state.evaluations
        n_offspring = min(LAMBDA, remaining)
        for _ in range(n_offspring):
            # 1. parent selection
            p1, p2 = np.random.choice(MU, size=2, replace=False)
            # 2. Intermediate recombination
            x = (parents[p1]+parents[p2]) / 2 
            sigma = (sigmas[p1]+sigmas[p2]) / 2
            # 3. Sigma mutation
            N0 = np.random.randn() 
            Ni = np.random.randn(dimension) 
            sigma = sigma * np.exp(tau_ * N0 + tau * Ni)
            sigma = np.maximum(sigma, sigma_min)
            # 4. Mutation of x with new sigma
            Z = np.random.randn(dimension)
            x = x + sigma * Z
            # 5. Keep solution whitin search domain
            x = np.clip(x,-5,5)
            offspring_x.append(x)
            offspring_sigma.append(sigma)
        offspring_x = np.array(offspring_x)
        offspring_sigma = np.array(offspring_sigma)
        offspring_fitness = np.array([problem(x) for x in offspring_x])
        # (mu + lambda) selection
        # combined_pop = np.vstack([parents, offspring])
        # combined_fitness = np.concatenate([parent_fitness, offspring_fitness])
        # 6. (mu, lambda)-selection
        best_index = np.argsort(offspring_fitness)[:MU]
        parents = offspring_x[best_index]
        sigmas = offspring_sigma[best_index]
        parent_fitness = offspring_fitness[best_index]

def create_problem(fid: int, dimension: int, instance: int, l: logger.Analyzer):
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=instance, problem_class=ProblemClass.BBOB)

    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    # l = logger.Analyzer(
    #     root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
    #     folder_name="run",  # the folder name to which the raw performance data will be stored
    #     algorithm_name="evolution strategy",  # name of your algorithm
    #     algorithm_info="Practical assignment part2 of the EA course",
    # )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem


if __name__ == "__main__":
    import time
    # this how you run your algorithm with 20 repetitions/independent run
   
    # setting
    FUNCTIONS = list(range(1,25))
    DIMENSIONS = [2,5,20]
    INSTANCES = list(range(1,26))
    FOLDER = "es_sa_baseline"

    l = logger.Analyzer(
        root="data",
        folder_name=FOLDER,
        algorithm_name="SA-ES",
        algorithm_info="Self-adaptive (15,100)-ES, intermediate recombination",
    )

    total_start = time.time()
    for dim in DIMENSIONS:
        for fid in FUNCTIONS:
            start = time.time()
            for inst in INSTANCES:
                problem = create_problem(fid, dimension=dim, instance=inst, l=l)
                np.random.seed(10000* dim + 100 * fid +inst)
                studentnumber1_studentnumber2_ES(problem)
                problem.reset()
                problem.detach_logger()
            print(f"F{fid:2d} {dim:2d}D: {len(INSTANCES)} instances "
                  f"in {time.time() - start:.1f} s")

    l.close() 
    print(f"Total: {(time.time() - total_start) / 60:.1f} min")
    # F23, _logger = create_problem(23, dimension)
    # F1, _logger = create_problem(1, dimension)
    # sigma = 0.5
    # for run in range(20): 
    #     print(f"\n--- Run {run + 1} ---")
    #     studentnumber1_studentnumber2_ES(F23, sigma=sigma)
    #     F23.reset() # it is necessary to reset the problem after each independent run
    # _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder


