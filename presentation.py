"""Portable, deterministic PDF plots and machine-readable experiment logs."""
import json
import os
from tempfile import gettempdir
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir())/"mh6832-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from market import RESULTS

def write(name, data):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/(name+".json")).write_text(json.dumps(data, indent=2)+"\n")

def plot(name, curves, xlabel, ylabel, log=False, dots=False):
    RESULTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.1, 2.18), layout="constrained")
    for (label, xs, ys), color, marker in zip(curves, ("#174778","#ab521d","#08756b"), ("o","s","^")):
        ax.plot(xs, ys, label=label, color=color, marker=marker if dots else None,
                markersize=4, linewidth=1.6)
    if log:
        ax.set_xscale("log")
    if dots and not log:
        ax.set_xticks(curves[0][1])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top","right"]].set_visible(False)
    if len(curves)>1:
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(RESULTS/(name+".pdf"), metadata={"CreationDate":None,"ModDate":None})
    # Display the figure inside the VS Code terminal before closing it.
    import io
    import base64
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    print("\033]1337;File=inline=1;width=90%:" + encoded + "\007", flush=True)
    plt.close(fig)
