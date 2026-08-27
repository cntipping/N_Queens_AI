import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import helper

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

def first_choice_stochastic(board_size, max_steps=5000, max_stale=200):
    state = helper.random_board(board_size)
    score = objective(state)
    stagnant = 0

    for step in range(max_steps):
        candidate = random_neighbor(state)
        candidate_score = objective(candidate)

        if candidate_score > score:
            state = candidate
            score = candidate_score
            stagnant = 0
            print(f"Iteration {step+1}: conflicts = {-score}")
            if -score == 0:
                print("Solution found!")
                break
        else:
            stagnant += 1
            if stagnant >= max_stale:
                print("No improvement for a while — stopping.")
                break

    return state