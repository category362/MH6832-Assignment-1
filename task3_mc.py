"""First-visit control. Each episode finishes before any policy change."""
import random
from market import ACTIONS, GAMMA, GRID, L, LOW, NAMES, PAIRS, RESULTS, START, evaluate, step
from presentation import write, plot
from task2_pi import solve as policy_iteration

RUNS = (("ES", 0., 683201), ("eps05", .05, 683202), ("eps20", .20, 683203))
CHECKPOINTS = (100, 500, 2000, 10000, 50000)
TEST_N = 20000

def choose(x, policy, epsilon, rng):
    if epsilon and rng.random() < epsilon:
        return rng.choice(ACTIONS[x])
    return policy[x-L]

def episode(policy, epsilon, es, rng):
    if es:
        x, a = rng.choice(PAIRS)
    else:
        x = START
        a = choose(x, policy, epsilon, rng)
    history = []
    while True:
        z, reward = step(x, a, rng)
        history.append((x, a, reward))
        if z not in ACTIONS:
            return history, z
        x = z
        a = choose(x, policy, epsilon, rng)

def improve(history, q, counts, policy):
    returns = []
    total = 0.
    for _, _, r in reversed(history):
        total = r + GAMMA*total
        returns.append(total)
    seen = set()
    for (x, a, _), g in zip(history, reversed(returns)):
        pair = (x, a)
        if pair in seen:
            continue
        seen.add(pair)
        counts[pair] += 1
        q[pair] += (g-q[pair])/counts[pair]
    for x in {x for x, _ in seen}:
        policy[x-L] = max(ACTIONS[x], key=lambda a: q[x,a])

def train(label, epsilon, seed, optimum):
    rng = random.Random(seed)
    policy = [0]*len(GRID)
    q, counts = dict.fromkeys(PAIRS, 0.), dict.fromkeys(PAIRS, 0)
    snapshots = []
    for n in range(1, CHECKPOINTS[-1]+1):
        history, _ = episode(policy, epsilon, label=="ES", rng)
        improve(history, q, counts, policy)
        if n in CHECKPOINTS:
            value = float(evaluate(policy, epsilon)[START-L])
            snapshots.append(dict(n=n, policy=policy.copy(), value=value, gap=optimum-value))
    visits = [dict(state=x, action=NAMES[a], count=counts[x,a], q=q[x,a]) for x,a in PAIRS]
    return dict(epsilon=epsilon, seed=seed, snapshots=snapshots, estimates=visits)

def test(policy, epsilon, seed):
    rng = random.Random(seed)
    low = weeks = 0
    for _ in range(TEST_N):
        history, z = episode(policy, epsilon, False, rng)
        low += z==LOW
        weeks += len(history)
    return dict(n=TEST_N, seed=seed, low=low, high=TEST_N-low, weeks=weeks,
                low_rate=low/TEST_N, high_rate=(TEST_N-low)/TEST_N, mean=weeks/TEST_N)

if __name__ == "__main__":
    optimum = policy_iteration()["values"][START-L]
    runs = {name: train(name, eps, seed, optimum) for name, eps, seed in RUNS}
    tests = {}
    for name, seed in (("ES",683211),("eps05",683212)):
        run = runs[name]
        tests[name] = test(run["snapshots"][-1]["policy"], run["epsilon"], seed)
    write("mc", dict(benchmark=optimum, runs=runs, tests=tests))
    curves = []
    for name, run in runs.items():
        label = "Exploring starts" if name=="ES" else f"$\\epsilon={run['epsilon']:.2f}$"
        curves.append((label, CHECKPOINTS, [s["gap"] for s in run["snapshots"]]))
    plot("exploration_sensitivity", curves, "Training episodes (log scale)",
         "Gap at $x_0$", log=True, dots=True)
    rows = []
    for label, t in zip(("Greedy after exploring starts", r"$\varepsilon$-greedy ($\varepsilon=0.05$)"),tests.values()):
        rows.append(f"{label} & {t['low_rate']:.5f} & {t['high_rate']:.5f} & {t['mean']:.2f}")
    (RESULTS/"table2.tex").write_text("".join(row+r" \\"+"\n" for row in rows))
