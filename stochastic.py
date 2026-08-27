import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

np.random.seed(1234)

def objective(board):
    return -helper.conflicts(board) 

def random_neighbor(board):
    n = len(board)
    col = np.random.randint(0, n)
    current_row = board[col]

    new_row = np.random.randint(0, n - 1)
    if new_row >= current_row:
        new_row += 1

    nb = board.copy()
    nb[col] = new_row
    return nb

def stochastic_hill_climbing_nqueens1(board_size, max_steps=5000, max_stale=500):
    state = helper.random_board(board_size)
    score = objective(state)
    stale_counter = 0

    for step in range(max_steps):
        candidate = random_neighbor(state)
        candidate_score = objective(candidate)

        if candidate_score > score:
            state = candidate
            score = candidate_score
            stale_counter = 0
            print(f"Iteration {step+1}: conflicts = {-score}")
            if -score == 0:
                print("Solution found!")
                break
        else:
            stale_counter += 1
            if stale_counter >= max_stale:
                print("No improvement for a while — stopping.")
                break

    return state