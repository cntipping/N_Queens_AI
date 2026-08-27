import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import helper

np.random.seed(1234)

def random_neighbor(board):
    n = len(board)
    col = np.random.randint(0, n)
    cur_row = board[col]

    new_row = np.random.randint(0, n - 1)
    if new_row >= cur_row:
        new_row += 1

    nb = board.copy()
    nb[col] = new_row
    return nb

def simulated_annealing_nqueens(board_size, max_steps=5000, start_temp=1.0, cooling=0.995):
    state = helper.random_board(board_size)
    state_conf = helper.conflicts(state)
    best_state = state
    best_conf = state_conf
    temp = start_temp
    trace = [state_conf]

    for step in range(1, max_steps + 1):
        temp *= cooling
        if temp <= 1e-6:
            break

        candidate = random_neighbor(state)
        candidate_conf = helper.conflicts(candidate)
        diff = candidate_conf - state_conf

        if diff < 0:
            state, state_conf = candidate, candidate_conf
        else:
            accept_prob = np.exp(-diff / temp)
            if np.random.rand() < accept_prob:
                state, state_conf = candidate, candidate_conf

        if state_conf < best_conf:
            best_state, best_conf = state, state_conf

        trace.append(state_conf)

        if best_conf == 0:
            break

    return best_state, trace