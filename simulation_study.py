import time, helper, annealing, first_choice_stochastic, stochastic, steepest_ascent
import numpy as np

def simulated_annealing_wrapper(n):
    board, history = annealing.simulated_annealing_nqueens(n)
    return board


def run_experiment(alg_name, alg_fn, n, runs=100):
    runtimes = []
    conflicts_list = []
    successes = 0

    for _ in range(runs):
        start = time.perf_counter()
        board = alg_fn(n)
        end = time.perf_counter()

        c = helper.conflicts(board)
        runtimes.append(end - start)
        conflicts_list.append(c)
        if c == 0:
            successes += 1

    avg_runtime = sum(runtimes) / runs
    avg_conflicts = sum(conflicts_list) / runs
    success_rate = successes / runs * 100.0

    return {
        "algorithm": alg_name,
        "n": n,
        "avg_runtime": avg_runtime,
        "avg_conflicts": avg_conflicts,
        "success_percent": success_rate,
    }

def steepest_hc_with_history(n):
    board = helper.random_board(n)
    current = board
    current_val = helper.conflicts(current)
    history = [current_val]
    for _ in range(1000):
        neighbors = helper.generate_neighbors(current)
        neighbor_vals = [helper.conflicts(nb) for nb in neighbors]
        best_idx = np.argmin(neighbor_vals)
        best_val = neighbor_vals[best_idx]
        if best_val < current_val:
            current = neighbors[best_idx]
            current_val = best_val
        else:
            break
        history.append(current_val)
    return current, history

def stochastic_hc_with_history(n):
    board = helper.random_board(n)
    current_val = helper.conflicts(board)
    history = [current_val]
    for _ in range(2000):
        nb = helper.random_neighbor(board)
        nb_val = helper.conflicts(nb)
        if nb_val < current_val:
            board = nb
            current_val = nb_val
        history.append(current_val)
    return board, history

def first_choice_with_history(n):
    board = helper.random_board(n)
    current_val = helper.conflicts(board)
    history = [current_val]
    for _ in range(2000):
        nb = helper.random_neighbor(board)
        nb_val = helper.conflicts(nb)
        if nb_val < current_val:
            board = nb
            current_val = nb_val
        history.append(current_val)
    return board, history

def simulated_annealing_with_history(n):
    return annealing.simulated_annealing_nqueens(n)

if __name__ == "__main__":
    results = []

    for n in (4, 8):
        results.append(run_experiment("Steepest asc. HC", steepest_ascent.hill_climbing_nqueens, n))
        results.append(run_experiment("Stochastic HC 1", stochastic.stochastic_hill_climb_nqueens, n))
        results.append(run_experiment("Stochastic HC 2", first_choice_stochastic.first_choice_stochastic, n))
        results.append(run_experiment("Simulated Annealing", annealing.simulated_annealing_wrapper, n))

    print(f"{'Algorithm':20} {'n':3} {'Avg run time (s)':16} {'Avg conflicts':15} {'% optimal':10}")
    for r in results:
        print(f"{r['algorithm']:20} {r['n']:3} {r['avg_runtime']:16.6f} {r['avg_conflicts']:15.3f} {r['success_percent']:10.1f}")