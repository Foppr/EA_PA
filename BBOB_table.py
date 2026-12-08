#Count how many BBOB runs reached the final target 1e-8
import glob
import json

TARGET = 1e-8
DIMENSIONS = [2, 5, 20]
ALGORITHMS = {"SA-ES": "data/es_sa_baseline", "SA-ES-restart": "data/es_sa_restart"}
GROUPS = {"Separable": range(1, 6), "Low or moderate cond.": range(6, 10), "High cond., unimodal": range(10, 15),
          "Multimodal, adeq. global": range(15, 20), "Multimodal, weak global": range(20, 25)}
# solved[alg][dim] = number of runs that reached the target, total[alg][dim] = number of runs
solved = {alg: {d: 0 for d in DIMENSIONS} for alg in ALGORITHMS}
total = {alg: {d: 0 for d in DIMENSIONS} for alg in ALGORITHMS}

for alg, folder in ALGORITHMS.items():
    for path in glob.glob(f"{folder}/*.json"):
        with open(path) as f:
            data = json.load(f)
        for scenario in data["scenarios"]:          # one scenario per dimension
            dim = scenario["dimension"]             # 2, 5, 20
            for run in scenario["runs"]:            # one run per instance
                total[alg][dim] += 1
                if run["best"]["y"] < TARGET:       # best value of run
                    solved[alg][dim] += 1
per_fun = {}
for alg, folder in ALGORITHMS.items():
    for path in glob.glob(f"{folder}/*.json"):
        with open(path) as f:
            data = json.load(f)
        for scenario in data["scenarios"]:          # one scenario per dimension
            per_fun[(alg, data["function_id"], scenario["dimension"])] = sum(run["best"]["y"]<TARGET for run in scenario["runs"])
for name, fids in GROUPS.items():
    cells = [" / ".join(str(sum(per_fun[(a, fid, dim)] for fid in fids)) for a in ALGORITHMS)
             for dim in DIMENSIONS]
    print(f"{name} & " + " & ".join(cells) + r" \\")
print()

# Totals per dimension
for dim in DIMENSIONS:
    cells = [f"{solved[a][dim]} ({100 * solved[a][dim] / total[a][dim]:.1f}\\%)" for a in ALGORITHMS]
    print(f"{dim} & " + " & ".join(cells) + r" \\")
cells = []
for a in ALGORITHMS:
    s, t = sum(solved[a].values()), sum(total[a].values())
    cells.append(f"{s} ({100 * s / t:.1f}\\%)")
print("All & " + " & ".join(cells) + r" \\")
