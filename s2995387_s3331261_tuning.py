from typing import List
import ioh
import numpy as np
import itertools
import csv
from s2995387_s3331261_GA import create_problem, s3331261_s2995387_GA

# you need to install this package `ioh`. Please see documentations here:
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import ProblemClass, get_problem, logger
from datetime import datetime

NOW = datetime.now().strftime('%d%h%H%M')
budget = 100_000
DIM_F18 = 50
DIM_F23 = 49

# configurations, evaluations per run, runs per problem
SCHEDULE = [(8, 5000, 1), (2, 5000, 1)]

# Make results reproducible
np.random.seed(42)

hyperparameter_space = {'population_size': [42, 45, 48],
                        'mutation_rate': [0.006, 0.007, 0.008],
                        'crossover_rate': [0.5, 0.6, 0.65],
                        'n_elites': [3, 4, 5],
                        'k': [3, 4]
                        }


def sample_configs(amount):
    keys = list(hyperparameter_space.keys())
    all_configs = []
    for config in (itertools.product(*hyperparameter_space.values())):
        all_configs.append(dict(zip(keys, config)))
    idx = np.random.choice(len(all_configs), size=amount, replace=False)
    configs = [all_configs[i] for i in idx]
    return configs

def one_run(problem, dimension, params, run_budget, seed):
    np.random.seed(seed)
    best = s3331261_s2995387_GA(problem, dimension, budget=run_budget, **params)
    used = problem.state.evaluations
    problem.reset()
    return best, used

def rank_score(scores):
    ranks = []
    for s in scores:
        better = 0
        equal = 0
        for t in scores:
            if t > s:
                better += 1
            elif t == s:
                equal += 1
        rang = better + (equal+1) / 2
        ranks.append(rang)
    return np.array(ranks)

def successive_halving(configs, F18, F23):
    total_used = 0
    log_rows = []
    for rung, (n_config, run_budget, n_runs) in enumerate(SCHEDULE):
        configs = configs[:n_config]
        F18_scores = []
        F23_scores = []
        for params in configs:
            score_F18 = 0
            score_F23 = 0
            for r in range(n_runs):
                best_F18, used_F18 = one_run(F18, dimension=DIM_F18, params=params, run_budget=run_budget, seed=1000*rung+r)
                best_F23, used_F23 = one_run(F23, dimension=DIM_F23, params=params, run_budget=run_budget, seed=1000*rung+r)
                total_used += used_F18 + used_F23
                score_F18+= best_F18
                score_F23 += best_F23
            avg_F18 = score_F18/n_runs
            avg_F23 = score_F23/n_runs
            F18_scores.append(avg_F18)
            F23_scores.append(avg_F23)
        combined = (rank_score(F18_scores) + rank_score(F23_scores)) / 2  # lower is better
        order = np.argsort(combined)
        # print(f"Round {rung}: {total_used} evaluations used.")
        if rung + 1 < len(SCHEDULE):
            n_next = SCHEDULE[rung + 1][0]
        else:
            n_next = 1
        for pos, i in enumerate(order):
            log_rows.append({
                "round": rung,
                "run_budget": run_budget, 
                **configs[i],
                "F18": F18_scores[i], 
                "F23": F23_scores[i],
                "avg_rank": combined[i], "kept": pos < n_next
            })
            # print(configs[i], F18_scores[i], F23_scores[i], combined[i])
        
        configs = [configs[i] for i in order]
    assert total_used <= budget
    print(total_used)
    with open(f"tuning_results_{NOW}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)    
    winner = configs[0]

    print(f'total used: {total_used}')

    return winner

def tune_hyperparameters():
    F18 = get_problem(18, dimension=50, instance=1, problem_class=ProblemClass.PBO)
    F23 = get_problem(23, dimension=49, instance=1, problem_class=ProblemClass.PBO)
    winner = successive_halving(sample_configs(SCHEDULE[0][0]), F18, F23)
    return winner["population_size"], winner["mutation_rate"], winner["crossover_rate"], winner["n_elites"], winner['k']
    
if __name__ == "__main__":
    pop_size, mut_rate, cross_rate, n_elite, k = tune_hyperparameters()

    print(pop_size)
    print(mut_rate)
    print(cross_rate)
    print(n_elite)
    print(k)