import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import helper

np.random.seed(1234)

def hill_climbing_with_random_restarts(search_fn, board_size, restarts=100):
    best_state = None
    lowest_conflicts = float('inf')

    for attempt in range(restarts):
        state = search_fn(board_size)
        conflict_count = helper.conflicts(state)
        print(f"Restart {attempt+1}/{restarts}: {conflict_count} conflicts")

        if conflict_count < lowest_conflicts:
            lowest_conflicts = conflict_count
            best_state = state

        if lowest_conflicts == 0:
            print("Found a perfect solution early!")
            break

    print(f"Best board found after {attempt+1} restarts with {lowest_conflicts} conflicts.")
    return best_state