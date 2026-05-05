"""Example submission for the epidemic competition.

Pick ``budget = 15`` seed nodes from the competition network so as to
maximize *peak active engagement* ``I(T=10)`` — the number of nodes
that are *currently infected* at horizon ``T``. Think of it as
spreading an idea where people lose interest over time: you want the
largest live audience at step ``T``, not the cumulative reach.

The simulator is fully deterministic: the numpy RNG is reseeded from
``rng_seed`` on every evaluator call, so identical ``seed_nodes``
always produce identical scores. You can optimize against this seeded
simulation locally before submitting.

The network is a bottleneck graph with five unequal communities of
sizes [80, 60, 60, 60, 40] joined by exactly two bridge edges per
community pair. Because the score is measured at a *fixed* time, seeds
must not only spread broadly — they must spread *in sync*, so that the
ignition wave in every community is still active at the same step
``T``. Strategies that ignite a single community early will have
already passed their peak and recovered by ``T``.

Workflow:
    1. Load the network with ``load_competition()``.
    2. Inspect its structure (degree, betweenness, communities, ...).
    3. Choose ``budget`` distinct node indices.
    4. Call ``evaluate(your_seeds)`` to score them.

Replace ``my_strategy`` with your own. Several baselines are shown for
reference.
"""

import networkx as nx
import numpy as np

from evaluator import evaluate, load_competition


def top_by_degree(A, k):
    """Top-``k`` nodes by (weighted) degree."""
    degrees = np.asarray(A, dtype=float).sum(axis=1)
    return np.argsort(-degrees, kind="stable")[:k].tolist()


def top_by_eigenvector(A, k):
    """Top-``k`` nodes by absolute principal-eigenvector entry."""
    A_sym = 0.5 * (A + A.T)
    _, eigvecs = np.linalg.eigh(A_sym)
    v = np.abs(eigvecs[:, -1])
    return np.argsort(-v, kind="stable")[:k].tolist()


def top_by_betweenness(A, k):
    """Top-``k`` nodes by shortest-path betweenness centrality."""
    G = nx.from_numpy_array(np.asarray(A, dtype=float))
    bc = nx.betweenness_centrality(G, normalized=True)
    return [int(node) for node, _ in
            sorted(bc.items(), key=lambda kv: -kv[1])[:k]]


def my_strategy(A, k):
    """Replace this body with your own selection logic.

    The example below picks the ``k`` nodes with the highest betweenness
    centrality, which on this bottleneck network recovers the
    cross-community bridges and produces a synchronized cascade that
    peaks right at ``T``.
    """
    return top_by_betweenness(A, k)


def main():
    A, params = load_competition()
    n = A.shape[0]
    k = params["budget"]
    print(f"Network: n={n}, edges={int(A.sum() // 2)}, "
          f"beta={params['beta']}, delta={params['delta']}, "
          f"budget k={k}, horizon T={params['horizon']}, "
          f"rng_seed={params['rng_seed']}")

    print("\nBaseline scores (higher I(T) = larger live audience at horizon):")
    for label, fn in [
        ("degree   ", top_by_degree),
        ("eigvec   ", top_by_eigenvector),
        ("betweennes", top_by_betweenness),
    ]:
        seeds = fn(A, k)
        print(f"  {label}: I(T) = {evaluate(seeds, A=A, **params):.0f}")

    submission = my_strategy(A, k)
    assert len(submission) == k, f"submission must have exactly {k} nodes"
    assert len(set(submission)) == k, "submission has duplicates"
    score = evaluate(submission, A=A, **params)
    print(f"\nMy submission I(T): {score:.0f}")
    print(f"Submission preview: "
          f"{submission[:10]}{' ...' if len(submission) > 10 else ''}")


if __name__ == "__main__":
    main()
