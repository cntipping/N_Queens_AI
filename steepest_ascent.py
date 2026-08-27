import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import helper

np.random.seed(1234)

def objective(board):
    return -helper.conflicts(board)

def generate_neighbors(board):
    n = len(board)
    neighbors = []
    for col in range(n):
        cur_row = board[col]
        for new_row in range(n):
            if new_row != cur_row:
                nb = board.copy()
                nb[col] = new_row
                neighbors.append(nb)
    return neighbors

def hill_climb_nqueens(board_size, n=1000):
    current_state = helper.random_board(board_size)
    current_score = objective(current_state)

    for step in range(n):
        candidates = generate_neighbors(current_state)
        candidate_scores = [objective(opt) for opt in candidates]

        top_idx = int(np.argmax(candidate_scores))
        best_state = candidates[top_idx]
        best_score = candidate_scores[top_idx]

        if best_score > current_score:
            current_state = best_state
            current_score = best_score
            print(f"Iteration {step+1}: conflicts = {-current_score}")
        else:
            print("No better neighbors found — halting.")
            break

    return current_state