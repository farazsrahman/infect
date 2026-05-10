"""Competition evaluator — discrete-time stochastic SIR.

Loads the competition network from ``competition_network.npz`` and runs
a synchronous discrete-time stochastic SIR simulation seeded at the
submitted node set. The numpy RNG is reseeded from the value baked into
the network file on every call, so identical submissions always produce
identical scores. The metric is *peak active engagement*

    I(T) = number of nodes in the infected state at step T.

Public API:
    load_competition()        -> (A, params)
    evaluate(seed_nodes)      -> float
    evaluate_with_history(...) -> (score, final_state, history)
"""

from pathlib import Path

import numpy as np

DEFAULT_NETWORK_PATH = Path(__file__).parent / "competition_network.npz"


def simulate_discrete_sir(A, beta, delta, seed_nodes, T=10, rng_seed=12345):
    """Discrete-time stochastic SIR with synchronous updates.

    At each step ``t = 1, ..., T``:
      1. Each node infected at the *start* of the step independently
         attempts to infect each currently-susceptible neighbour with
         probability ``beta``.
      2. Each (start-of-step) infected node independently recovers with
         probability ``delta``.

    Updates are synchronous: a node infected this step neither spreads
    nor recovers until the next step.

    Random numbers are drawn in deterministic node-index order so every
    call with identical arguments returns the same trajectory.

    Returns
    -------
    final_state : ndarray, shape (n,), dtype int8
        Final state with values ``{0=S, 1=I, 2=R}``.
    history : dict
        Trajectory: ``{"t": [0..T], "S": [...], "I": [...], "R": [...]}``.
    """
    A_bool = np.asarray(A) > 0
    n = A_bool.shape[0]
    rng = np.random.default_rng(rng_seed)

    state = np.zeros(n, dtype=np.int8)
    state[list(seed_nodes)] = 1

    t_log = [0]
    S_log = [int((state == 0).sum())]
    I_log = [int((state == 1).sum())]
    R_log = [int((state == 2).sum())]

    for t in range(1, T + 1):
        infected_at_start = np.where(state == 1)[0]
        new_state = state.copy()

        for i in infected_at_start:
            susceptible_neighbors = np.where(A_bool[i] & (state == 0))[0]
            if susceptible_neighbors.size:
                draws = rng.random(susceptible_neighbors.size)
                hits = susceptible_neighbors[draws < beta]
                new_state[hits] = 1

        if infected_at_start.size:
            rec_draws = rng.random(infected_at_start.size)
            recovered = infected_at_start[rec_draws < delta]
            new_state[recovered] = 2

        state = new_state
        t_log.append(t)
        S_log.append(int((state == 0).sum()))
        I_log.append(int((state == 1).sum()))
        R_log.append(int((state == 2).sum()))

    history = {
        "t": np.array(t_log),
        "S": np.array(S_log),
        "I": np.array(I_log),
        "R": np.array(R_log),
    }
    return state, history


def load_competition(path=DEFAULT_NETWORK_PATH):
    """Load the network and the calibrated SIR parameters.

    Returns
    -------
    A : ndarray, shape (n, n)
        Adjacency matrix.
    params : dict
        ``{"beta": float, "delta": float, "budget": int,
           "horizon": int, "rng_seed": int}``.
    """
    data = np.load(path)
    A = data["A"]
    params = {
        "beta": float(data["beta"]),
        "delta": float(data["delta"]),
        "budget": int(data["budget"]),
        "horizon": int(data["horizon"]),
        "rng_seed": int(data["rng_seed"]),
    }
    return A, params


def _resolve(A, beta, delta, budget, horizon, rng_seed):
    if any(x is None for x in (A, beta, delta, budget, horizon, rng_seed)):
        A_loaded, params = load_competition()
        if A is None:
            A = A_loaded
        if beta is None:
            beta = params["beta"]
        if delta is None:
            delta = params["delta"]
        if budget is None:
            budget = params["budget"]
        if horizon is None:
            horizon = params["horizon"]
        if rng_seed is None:
            rng_seed = params["rng_seed"]
    return A, beta, delta, budget, horizon, rng_seed


def _validate_seeds(seed_nodes, n, budget):
    seed_list = [int(s) for s in seed_nodes]
    if len(seed_list) != budget:
        raise ValueError(
            f"Submission must contain exactly {budget} nodes "
            f"(got {len(seed_list)})."
        )
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Submission contains duplicate node indices.")
    if any(not (0 <= s < n) for s in seed_list):
        raise ValueError(f"Node indices must lie in [0, {n}).")
    return seed_list


def evaluate(seed_nodes, A=None, beta=None, delta=None,
             budget=None, horizon=None, rng_seed=None):
    """Run the discrete SIR and return ``I(T)`` — count of actively infected at step ``T``."""
    A, beta, delta, budget, horizon, rng_seed = _resolve(
        A, beta, delta, budget, horizon, rng_seed
    )
    seed_list = _validate_seeds(seed_nodes, A.shape[0], budget)
    final_state, _ = simulate_discrete_sir(
        A, beta, delta, seed_list, T=horizon, rng_seed=rng_seed
    )
    return float((final_state == 1).sum())


def evaluate_batch(seed_sets, A=None, beta=None, delta=None,
                   budget=None, horizon=None, rng_seed=None):
    """Naive batched scoring: loops ``evaluate`` over a list of seed lists.

    Loads the network once and forwards it to every call so there is no
    repeated disk read. Returns an ``np.ndarray`` of shape ``(len(seed_sets),)``.
    """
    A, beta, delta, budget, horizon, rng_seed = _resolve(
        A, beta, delta, budget, horizon, rng_seed
    )
    scores = np.empty(len(seed_sets), dtype=float)
    for i, seeds in enumerate(seed_sets):
        scores[i] = evaluate(
            seeds, A=A, beta=beta, delta=delta,
            budget=budget, horizon=horizon, rng_seed=rng_seed,
        )
    return scores


def evaluate_batch_fast(seed_sets, A=None, beta=None, delta=None,
                        budget=None, horizon=None, rng_seed=None):
    """Vectorized batched scoring (Tier 2).

    Simulates all ``B = len(seed_sets)`` candidates simultaneously by
    carrying a ``(B, n)`` state and reducing each step to a single GEMM
    plus elementwise ops. Uses per-node infection draws
    ``P_inf = 1 - (1-beta)^(# infected neighbors)`` rather than the
    per-edge Bernoulli of the official evaluator, so the *distribution*
    of trajectories is identical but the realized scores at a fixed seed
    will differ. Use ``evaluate`` for the official score.
    """
    A, beta, delta, budget, horizon, rng_seed = _resolve(
        A, beta, delta, budget, horizon, rng_seed
    )
    n = A.shape[0]
    B = len(seed_sets)
    for seeds in seed_sets:
        _validate_seeds(seeds, n, budget)

    A_num = (np.asarray(A) > 0).astype(np.float32)
    rng = np.random.default_rng(rng_seed)

    S = np.ones((B, n), dtype=bool)
    I = np.zeros((B, n), dtype=bool)
    for b, seeds in enumerate(seed_sets):
        idx = np.asarray(seeds, dtype=np.intp)
        I[b, idx] = True
        S[b, idx] = False

    log_q = np.log1p(-beta)  # log(1 - beta), stable for small beta
    for _ in range(horizon):
        inf_count = I.astype(np.float32) @ A_num         # (B, n)
        p_inf = -np.expm1(inf_count * log_q)              # 1 - (1-beta)^k
        new_inf = (rng.random((B, n), dtype=np.float32) < p_inf) & S
        new_rec = (rng.random((B, n), dtype=np.float32) < delta) & I
        S &= ~new_inf
        I = (I & ~new_rec) | new_inf

    return I.sum(axis=1).astype(float)


def evaluate_with_history(seed_nodes, A=None, beta=None, delta=None,
                          budget=None, horizon=None, rng_seed=None):
    """Like ``evaluate`` but also returns ``final_state`` and the S/I/R trajectory."""
    A, beta, delta, budget, horizon, rng_seed = _resolve(
        A, beta, delta, budget, horizon, rng_seed
    )
    seed_list = _validate_seeds(seed_nodes, A.shape[0], budget)
    final_state, history = simulate_discrete_sir(
        A, beta, delta, seed_list, T=horizon, rng_seed=rng_seed
    )
    score = float((final_state == 1).sum())
    return score, final_state, history


if __name__ == "__main__":
    A, params = load_competition()
    print(f"Loaded competition network: n={A.shape[0]}, "
          f"edges={int(A.sum() // 2)}")
    print(f"Parameters: {params}")
