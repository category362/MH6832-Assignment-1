"""One market for enumeration, training and testing. Money is in mills."""
from functools import cache
from itertools import product
from math import expm1, prod
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GRID = tuple(range(20, 31))
L, START, H = GRID[0], 25, 31
ALPHA, GAMMA = 0.05, 0.95
P = tuple((45 + 2*i)/100 for i in range(10))
UP, DOWN = 10, -8  # percentages
MENU = ((10000,) + (0,)*9, (0,)*9 + (20000,), (2400,)*10)
NAMES = "ABC"
ACTIONS = {x: tuple(a for a, w in enumerate(MENU) if sum(w) <= 1000*x) for x in GRID}
PAIRS = tuple((x, a) for x in GRID for a in ACTIONS[x])
# Nonzero holdings only. An omitted stock cannot affect this portfolio's gain.
LEGS = tuple(tuple((i, w*UP//100, w*DOWN//100) for i, w in enumerate(row) if w)
             for row in MENU)
LOW, HIGH = L-1, H

@cache
def settle(x, gain):
    y = 1000*x + gain
    next_x = max(LOW, min(HIGH, y//1000))
    return next_x, -expm1(-ALPHA*y/1000)

def step(x, a, rng):
    gain = sum(up if rng.random() < P[i] else down for i, up, down in LEGS[a])
    return settle(x, gain)

@cache
def kernel():
    """Row per state/action. Last two columns are probabilities of Low, High."""
    reward = np.zeros((len(GRID), len(MENU)))
    transition = np.zeros((*reward.shape, len(GRID)+2))
    for bits in product((False, True), repeat=len(P)):
        probability = prod(p if bit else 1-p for bit, p in zip(bits, P))
        gains = [sum(up if bits[i] else down for i, up, down in legs) for legs in LEGS]
        for x, a in PAIRS:
            z, r = settle(x, gains[a])
            col = len(GRID) if z == LOW else len(GRID)+1 if z == HIGH else z-L
            transition[x-L, a, col] += probability
            reward[x-L, a] += probability*r
    return reward, transition

def q_values(v):
    reward, transition = kernel()
    q = reward + GAMMA*(transition[:, :, :len(GRID)] @ v)
    for x in GRID:
        q[x-L, len(ACTIONS[x]):] = -np.inf  # menu ordered by budget
    return q

def evaluate(policy, epsilon=0.0):
    reward, transition = kernel()
    weights = np.zeros_like(reward)
    for x, a in zip(GRID, policy, strict=True):
        assert a in ACTIONS[x]
        weights[x-L, list(ACTIONS[x])] = epsilon/len(ACTIONS[x])
        weights[x-L, a] += 1-epsilon
    p = np.einsum("sa,saz->sz", weights, transition[:, :, :len(GRID)])
    r = (weights*reward).sum(axis=1)
    matrix = np.eye(len(GRID))-GAMMA*p
    v = np.linalg.solve(matrix, r)
    assert np.max(np.abs(matrix @ v-r)) < 1e-12
    return v
