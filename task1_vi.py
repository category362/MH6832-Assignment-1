import numpy as np
from market import GRID, START, L, q_values
from presentation import write, plot

ETA = 1e-10

def solve():
    v = np.zeros(len(GRID))
    trace = [0.0]
    while True:
        updated = q_values(v).max(axis=1)
        delta = float(np.max(np.abs(updated-v)))
        v = updated
        trace.append(float(v[START-L]))
        if delta <= ETA:
            break
    return dict(values=v.tolist(), policy=q_values(v).argmax(axis=1).tolist(),
                trace=trace, last_delta=delta, eta=ETA)

if __name__ == "__main__":
    result = solve()
    write("vi", result)
    plot("value_iteration", [("VI", range(len(result["trace"])), result["trace"])],
         "Sweep k", "Value at $x_0$")
