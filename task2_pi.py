import numpy as np
from market import GRID, L, START, NAMES, RESULTS, evaluate, q_values
from presentation import write, plot
from task1_vi import solve as value_iteration

TIE = 1e-12

def solve():
    policy = np.zeros(len(GRID), dtype=int)
    policies, trace = [], []
    while True:
        v = evaluate(policy)
        policies.append(policy.tolist())
        trace.append(float(v[START-L]))
        q = q_values(v)
        acceptable = q >= q.max(axis=1)[:, None]-TIE
        improved = np.where(acceptable[np.arange(len(GRID)),policy], policy,
                            acceptable.argmax(axis=1))
        if np.array_equal(policy, improved):
            return dict(values=v.tolist(), policies=policies, trace=trace)
        policy = improved

if __name__ == "__main__":
    result = solve()
    vi = value_iteration()
    result["max_error"] = float(np.max(np.abs(np.subtract(vi["values"],result["values"]))))
    result["different_choices"] = [x for x,a,b in zip(GRID,vi["policy"],result["policies"][-1]) if a!=b]
    assert result["max_error"] <= 2e-9
    write("pi", result)
    plot("policy_iteration", [("PI", range(len(result["trace"])), result["trace"])],
         "Policy round j", "Value at $x_0$", dots=True)
    history = result["policies"]
    rows = [" & ".join([str(x)]+[NAMES[h[x-L]] for h in (history[0], history[1], history[-1])])
            for x in (23,25)]
    (RESULTS/"table1.tex").write_text("".join(row+r" \\"+"\n" for row in rows))
