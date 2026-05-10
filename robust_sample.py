"""Large-scale robust uniform sampling on GPU with JAX.

Samples `--num-samples` random 15-seed sets uniformly (without replacement
within a set), scores each one `--num-seeds` times with the SIR simulator,
takes the median per candidate as the robust score, and writes:

  outputs/top5percent_robust_score_{num_samples}samples_{num_seeds}seeds.txt
  outputs/robust_sample.png

Designed for a CUDA box (e.g. A5000). On the compute node, install:

    pip install -U "jax[cuda12]"

JAX falls back to CPU automatically if no accelerator is found.

Example:
    python robust_sample.py --num-samples 1000000 --num-seeds 10
"""
import argparse
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")  # no display on a compute node
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from evaluator import load_competition

OUTPUTS_DEFAULT = Path(__file__).parent / "outputs"


def make_runner(A_f, beta, delta, horizon):
    """Build a JIT-compiled SIR runner that scores a (B, budget) seed batch.

    All non-array inputs are baked in as Python constants so the compiled
    XLA program is reused across calls (only `seed_sets` shape and `key`
    vary at runtime).
    """
    log_q = math.log1p(-beta)  # plain Python float — baked into the trace

    @jax.jit
    def run(seed_sets, key):
        n = A_f.shape[0]
        # Build initial I mask: True at seed indices, False elsewhere. (B, n)
        I0 = jax.vmap(
            lambda s: jnp.zeros(n, dtype=jnp.bool_).at[s].set(True)
        )(seed_sets)
        S0 = ~I0

        def step(carry, key_t):
            S, I = carry
            k_inf, k_rec = jax.random.split(key_t)
            inf_count = I.astype(jnp.float32) @ A_f          # (B, n)
            p_inf = -jnp.expm1(inf_count * log_q)             # 1 - (1-beta)^k
            new_inf = (jax.random.uniform(k_inf, S.shape) < p_inf) & S
            new_rec = (jax.random.uniform(k_rec, I.shape) < delta) & I
            return (S & ~new_inf, (I & ~new_rec) | new_inf), None

        keys = jax.random.split(key, horizon)                 # (T, 2)
        (_, I_T), _ = jax.lax.scan(step, (S0, I0), keys)
        return I_T.sum(axis=1).astype(jnp.float32)            # (B,)

    return run


def make_uniform_sampler(n, budget):
    """JIT'd uniform-without-replacement sampler. Returns (chunk, budget) int32."""
    @jax.jit
    def sample_chunk(keys):
        return jax.vmap(
            lambda k: jax.random.choice(k, n, shape=(budget,), replace=False)
        )(keys).astype(jnp.int32)
    return sample_chunk


def make_stratified_sampler(n, budget, block_sizes, quotas, freq=None):
    """JIT'd community-stratified sampler.

    For each community c with quota k_c, draw k_c distinct nodes via
    Efraimidis-Spirakis (keys = Exp(1) / w_c, take smallest-k). If `freq`
    is None, weights default to uniform within each community.
    """
    assert sum(quotas) == budget, (sum(quotas), budget)
    assert sum(block_sizes) == n, (sum(block_sizes), n)

    starts = np.cumsum([0] + list(block_sizes))
    comm_idx, comm_w = [], []
    for c, size in enumerate(block_sizes):
        comm_idx.append(jnp.arange(starts[c], starts[c + 1], dtype=jnp.int32))
        if freq is None:
            w = np.ones(size, dtype=np.float32) / size
        else:
            w = freq[starts[c]:starts[c + 1]].astype(np.float32)
            w = w / w.sum()
        comm_w.append(jnp.asarray(w))
    quotas_t = tuple(int(k) for k in quotas)

    @jax.jit
    def sample_chunk(keys):
        cols = []
        for c, k_c in enumerate(quotas_t):
            idx_c, w_c = comm_idx[c], comm_w[c]

            def per_key(k, c=c, idx_c=idx_c, w_c=w_c, k_c=k_c):
                kk = jax.random.fold_in(k, c)
                E = jax.random.exponential(kk, shape=w_c.shape)
                rk = E / w_c
                _, local = jax.lax.top_k(-rk, k_c)   # smallest-k
                return idx_c[local]

            cols.append(jax.vmap(per_key)(keys))
        return jnp.concatenate(cols, axis=1).astype(jnp.int32)

    return sample_chunk


def load_freq_from_txt(path, n):
    """Compute per-node appearance counts from a robust_sample.txt file."""
    freq = np.zeros(n, dtype=np.int64)
    n_lines = 0
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            _, seeds_str = line.split("\t", 1)
            idx = np.fromstring(seeds_str, sep=",", dtype=np.int32)
            freq[idx] += 1
            n_lines += 1
    return freq, n_lines


def sample_seeds(num_samples, budget, sample_chunk_fn, rng_seed, chunk=200_000):
    """Drive a JIT'd `sample_chunk_fn` to produce `num_samples` (..., budget) int32.

    Single JIT compile for a fixed `chunk` shape; the last partial chunk is
    padded so we never recompile.
    """
    chunk = min(chunk, num_samples)
    master = jax.random.PRNGKey(rng_seed)
    out = np.empty((num_samples, budget), dtype=np.int32)
    pbar = tqdm(total=num_samples, unit="sample", unit_scale=True,
                desc="sampling", smoothing=0.1)
    for start in range(0, num_samples, chunk):
        end = min(start + chunk, num_samples)
        size = end - start
        chunk_key = jax.random.fold_in(master, start)
        keys = jax.random.split(chunk_key, chunk)
        result = np.asarray(sample_chunk_fn(keys))
        out[start:end] = result[:size]
        pbar.update(size)
    pbar.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-samples", type=int, required=True,
                    help="number of candidate seed sets to sample and score")
    ap.add_argument("--num-seeds", type=int, default=5,
                    help="number of independent SIR runs per candidate")
    ap.add_argument("--chunk-size", type=int, default=50_000,
                    help="batch size handed to a single JAX run() call")
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="seed for the candidate-sampling RNG (numpy)")
    ap.add_argument("--sampler", choices=["uniform", "stratified"],
                    default="uniform",
                    help="candidate distribution: uniform over all nodes, "
                         "or community-stratified with per-community quotas")
    ap.add_argument("--block-sizes", type=str, default="80,60,60,60,40",
                    help="comma-separated SBM block sizes (must sum to n)")
    ap.add_argument("--quotas", type=str, default="2,3,3,3,4",
                    help="comma-separated per-community quotas (must sum to budget)")
    ap.add_argument("--prior-txt", type=Path, default=None,
                    help="prior robust_sample txt to derive per-community marginal "
                         "weights from; ignored unless --sampler stratified. "
                         "Defaults to outputs/{prefix}robust_sample_uniform.txt")
    ap.add_argument("--network", type=str, default="competition",
                    help="network to load; 'competition' uses competition_network.npz "
                         "with no output prefix (back-compat); any other value loads "
                         "{network}_network.npz and prefixes all outputs with "
                         "'{network}_'")
    ap.add_argument("--stratified-uniform", action="store_true",
                    help="for --sampler stratified, use uniform-within-community "
                         "weights instead of marginals from --prior-txt")
    ap.add_argument("--save-top-k", type=int, default=None,
                    help="number of top-scoring candidates to write to disk; "
                         "default is ceil(5%% of --num-samples)")
    ap.add_argument("--outputs", type=Path, default=OUTPUTS_DEFAULT)
    args = ap.parse_args()

    args.outputs.mkdir(parents=True, exist_ok=True)

    if args.network == "competition":
        prefix = ""
        network_path = None
    else:
        prefix = f"{args.network}_"
        network_path = Path(f"{args.network}_network.npz")
    if args.prior_txt is None:
        args.prior_txt = args.outputs / f"{prefix}robust_sample_uniform.txt"

    A, params = (load_competition(network_path) if network_path is not None
                 else load_competition())
    n = A.shape[0]
    budget = params["budget"]
    horizon = params["horizon"]
    beta = float(params["beta"])
    delta = float(params["delta"])

    print(f"jax devices: {jax.devices()}")
    print(f"network: n={n}, budget={budget}, horizon={horizon}, "
          f"beta={beta}, delta={delta}")
    print(f"args: sampler={args.sampler}, num_samples={args.num_samples}, "
          f"num_seeds={args.num_seeds}, chunk_size={args.chunk_size}")

    A_f = jnp.asarray((np.asarray(A) > 0).astype(np.float32))

    if args.sampler == "uniform":
        dist_name = "uniform"
        sample_chunk_fn = make_uniform_sampler(n, budget)
    else:
        block_sizes = [int(x) for x in args.block_sizes.split(",")]
        quotas = [int(x) for x in args.quotas.split(",")]
        freq = None
        if not args.stratified_uniform:
            if not args.prior_txt.exists():
                raise FileNotFoundError(
                    f"--prior-txt {args.prior_txt} not found; either pass an "
                    f"existing file or use --stratified-uniform"
                )
            print(f"loading prior marginals from {args.prior_txt}...")
            freq, n_prior = load_freq_from_txt(args.prior_txt, n)
            print(f"  parsed {n_prior:,} prior candidates  "
                  f"(min freq={freq.min()}, max={freq.max()})")
        dist_name = ("stratified_uniform" if freq is None
                     else "stratified_marginal")
        print(f"stratified: block_sizes={block_sizes}, quotas={quotas}")
        sample_chunk_fn = make_stratified_sampler(
            n, budget, block_sizes, quotas, freq=freq
        )

    print(f"\nsampling {args.num_samples} candidate sets ({dist_name})...")
    t0 = time.perf_counter()
    seed_sets = sample_seeds(
        args.num_samples, budget, sample_chunk_fn, args.rng_seed
    )
    print(f"  done in {time.perf_counter() - t0:.2f}s")

    chunk = min(args.chunk_size, args.num_samples)
    pad = (-args.num_samples) % chunk
    if pad:
        padded = np.concatenate(
            [seed_sets, np.zeros((pad, budget), dtype=np.int32)], axis=0
        )
    else:
        padded = seed_sets
    n_chunks = padded.shape[0] // chunk
    print(f"chunking: chunk={chunk}, n_chunks={n_chunks}, pad={pad}")

    run = make_runner(A_f, beta, delta, horizon)

    print(f"\nrunning {args.num_seeds} robust evals "
          f"({args.num_seeds * n_chunks} total chunks)...")
    runs_all = np.empty((args.num_seeds, args.num_samples), dtype=np.float32)
    pbar = tqdm(total=args.num_seeds * padded.shape[0],
                unit="eval", unit_scale=True, desc="evaluating",
                smoothing=0.1)
    last_summary = ""
    for s in range(args.num_seeds):
        key = jax.random.PRNGKey(1000 + s)
        chunk_results = []
        # Set postfix once per seed; carry forward the previous seed's
        # mean/max so columns don't disappear and cause flicker.
        pbar.set_postfix_str(f"seed {s + 1}/{args.num_seeds}{last_summary}")
        for c in range(n_chunks):
            ck = jax.random.fold_in(key, c)
            seeds_chunk = jnp.asarray(padded[c * chunk:(c + 1) * chunk])
            scores_chunk = run(seeds_chunk, ck)
            # Block until kernel finishes so rate reflects real work.
            scores_np = np.asarray(scores_chunk)
            chunk_results.append(scores_np)
            pbar.update(chunk)
        flat = np.concatenate(chunk_results)[:args.num_samples]
        runs_all[s] = flat
        running_median = np.median(runs_all[:s + 1], axis=0)
        last_summary = (f"  robust mean={running_median.mean():.1f}  "
                        f"max={running_median.max():.0f}")
        pbar.set_postfix_str(f"seed {s + 1}/{args.num_seeds}{last_summary}")
    pbar.close()

    robust_scores = np.median(runs_all, axis=0)
    print(f"\nrobust scores: mean={robust_scores.mean():.2f}  "
          f"std={robust_scores.std(ddof=1):.2f}  "
          f"min={robust_scores.min():.0f}  max={robust_scores.max():.0f}")

    if args.save_top_k is not None:
        K = max(1, min(args.save_top_k, args.num_samples))
    else:
        K = max(1, int(np.ceil(0.05 * args.num_samples)))
    top_idx = np.argpartition(-robust_scores, K - 1)[:K]
    top_idx = top_idx[np.argsort(-robust_scores[top_idx])]

    out_txt = args.outputs / f"{prefix}robust_sample_{dist_name}.txt"
    with open(out_txt, "w") as f:
        f.write(f"# top {K} of {args.num_samples} candidates "
                f"(median over {args.num_seeds} runs)\n")
        f.write(f"# columns: robust_score<TAB>seed_set "
                f"(comma-separated ints, length {budget})\n")
        for i in top_idx:
            seeds_str = ",".join(str(x) for x in seed_sets[i].tolist())
            f.write(f"{robust_scores[i]:.1f}\t{seeds_str}\n")
    print(f"wrote {out_txt}")

    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200,
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(9, 5))
    lo, hi = int(robust_scores.min()), int(robust_scores.max())
    bins = np.arange(lo, hi + 2) - 0.5
    ax.hist(robust_scores, bins=bins, color="#2c8a4a",
            edgecolor="white", linewidth=0.4, alpha=0.92)

    mean = robust_scores.mean()
    median = np.median(robust_scores)
    q05, q95 = np.quantile(robust_scores, [0.05, 0.95])

    ax.axvspan(q05, q95, color="#2c8a4a", alpha=0.08,
               label=f"5-95% range: [{q05:.0f}, {q95:.0f}]")
    ax.axvline(mean, color="#d8543b", linestyle="--", linewidth=1.6,
               label=f"mean = {mean:.1f}")
    ax.axvline(median, color="#1a4f2c", linestyle=":", linewidth=1.6,
               label=f"median = {median:.0f}")

    stats_text = (f"min   = {robust_scores.min():.0f}\n"
                  f"max   = {robust_scores.max():.0f}\n"
                  f"N      = {args.num_samples}\n"
                  f"seeds  = {args.num_seeds}")
    ax.text(0.985, 0.6, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9, family="monospace",
            bbox=dict(facecolor="white", edgecolor="#cccccc",
                      boxstyle="round,pad=0.4"))

    ax.set_xlabel("robust score: median $I(T)$ over runs")
    ax.set_ylabel("count")
    ax.set_title(
        f"Robust {dist_name} sampling — {args.num_samples} candidates, "
        f"{args.num_seeds} seeds"
    )
    ax.set_xlim(0, 300)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    out_png = args.outputs / f"{prefix}robust_sample_{dist_name}.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
