"""Plot S/I/R discrete-SIR trajectories for each baseline strategy.

Loads the competition network, runs the evaluator on each baseline
selection, and writes:

  - ``outputs/dynamics_plot.png`` — 2x2 grid of S(t)/I(t)/R(t) curves,
    one panel per algorithm. The score I(T) is highlighted with a red
    dot at the horizon, and the title shows the curve's overall peak.
  - ``outputs/dynamics_summary.csv`` — final scores and peak times.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluator import evaluate_with_history, load_competition
from example_submission import (
    top_by_betweenness,
    top_by_degree,
    top_by_eigenvector,
)

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)
PLOT_PATH = OUT_DIR / "dynamics_plot.png"
CSV_PATH = OUT_DIR / "dynamics_summary.csv"

RANDOM_ALG_SEED = 0


def random_selection(A, k, seed):
    n = np.asarray(A).shape[0]
    return np.random.default_rng(seed).choice(n, size=k, replace=False).tolist()


def main():
    A, params = load_competition()
    n = A.shape[0]
    k = params["budget"]
    T = params["horizon"]

    strategies = [
        ("degree", top_by_degree(A, k)),
        ("eigenvector", top_by_eigenvector(A, k)),
        ("betweenness", top_by_betweenness(A, k)),
        # ("random", random_selection(A, k, RANDOM_ALG_SEED)),
        ("farmed", [25,68,123,102,131,155,171,149,245,241,202,279,269,280,267])
    ]

    rows = []
    histories = {}
    for name, seeds in strategies:
        score, _, history = evaluate_with_history(seeds, A=A, **params)
        histories[name] = history
        I_arr = history["I"]
        t_peak = int(history["t"][int(np.argmax(I_arr))])
        rows.append({
            "strategy": name,
            "score_I_T": score,
            "I_max": int(I_arr.max()),
            "t_peak": t_peak,
            "S_T": int(history["S"][-1]),
            "I_T": int(history["I"][-1]),
            "R_T": int(history["R"][-1]),
            "ever_infected_T": int(n - history["S"][-1]),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(CSV_PATH, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (name, _) in zip(axes.flatten(), strategies):
        h = histories[name]
        ax.plot(h["t"], h["S"], color="C0", label="S(t)", lw=2)
        ax.plot(h["t"], h["I"], color="C3", label="I(t)", lw=2)
        ax.plot(h["t"], h["R"], color="C2", label="R(t)", lw=2)
        row = summary.loc[summary.strategy == name].iloc[0]
        score = int(row["score_I_T"])
        t_peak = int(row["t_peak"])
        I_max = int(row["I_max"])
        ax.axvline(T, color="k", ls=":", alpha=0.4)
        ax.scatter([T], [score], color="C3", s=60, zorder=5,
                   edgecolor="k", linewidth=0.8)
        ax.set_title(
            f"{name}  —  I(T={T}) = {score}   "
            f"[peak {I_max} at t={t_peak}]"
        )
        ax.set_xlabel("time step t")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, T)
        ax.set_ylim(0, n)
        ax.legend(loc="center right", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("number of nodes")
    fig.suptitle(
        f"Discrete stochastic SIR (n={n}, k={k}, T={T}, "
        f"beta={params['beta']}, delta={params['delta']}, "
        f"rng_seed={params['rng_seed']})  —  score = I(T)"
    )
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=120)
    plt.close(fig)

    print(f"Wrote dynamics plot to {PLOT_PATH}")
    print(f"Wrote summary CSV to {CSV_PATH}")
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
