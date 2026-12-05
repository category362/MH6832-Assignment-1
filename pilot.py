"""Short, standalone episode-length pilot with an independent random stream."""
import random
from market import ACTIONS, START, step
from presentation import write

def pilot():
    results = {}
    for mode in ("A","B","C","uniform"):
        rng = random.Random(6832)
        times = []
        for _ in range(2000):
            x, t = START, 0
            while x in ACTIONS:
                a = rng.choice(ACTIONS[x]) if mode=="uniform" else "ABC".index(mode)
                x, _ = step(x, a if a in ACTIONS[x] else 0, rng)
                t += 1
            times.append(t)
        results[mode] = dict(mean=sum(times)/len(times), p95=sorted(times)[1899], maximum=max(times))
    return results

if __name__ == "__main__":
    write("pilot", pilot())
