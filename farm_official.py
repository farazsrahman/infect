"""Farm the official `evaluate()` for high-scoring seed sets.

The official evaluator is deterministic: rng_seed=12345 is baked into the
network file, so each candidate gets one score and that score *is* the
leaderboard score. There is no robust averaging to do here — just brute
search.

Speed is CPU-bound (Python loop + per-edge Bernoulli draws), so we use
`multiprocessing.Pool` to scale across cores. Threading is GIL-throttled
and not worth attempting; see the README for a Cython/free-threaded path
if you need more throughput than 32 cores can deliver.

Candidate-set sampling reuses the JAX samplers from `robust_sample.py`
(uniform / stratified-marginal / stratified-uniform).

Outputs:
    outputs/farm_official_{dist_name}.txt   # top-K candidates, score-sorted
    outputs/farm_official_{dist_name}.png   # score distribution histogram

Example:
    python farm_official.py --num-samples 1000000 --num-proc 32 \
        --sampler stratified --save-top-k 1000
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from evaluator import evaluate, load_competition
from robust_sample import (
    OUTPUTS_DEFAULT,
    load_freq_from_txt,
    make_stratified_sampler,
    make_uniform_sampler,
    sample_seeds,
)


# Module-level globals populated once per worker; avoids repickling A and
# params on every task.
_WORKER_A = None
_WORKER_PARAMS = None


def _init_pool(A, params):
    global _WORKER_A, _WORKER_PARAMS
    _WORKER_A = A
    _WORKER_PARAMS = params


def _eval_one(seeds):
    return evaluate(seeds.tolist(), A=_WORKER_A, **_WORKER_PARAMS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-samples", type=int, required=True,
                    help="number of candidate seed sets to sample and score")
    ap.add_argument("--num-proc", type=int, required=True,
                    help="number of worker processes for parallel scoring")
    ap.add_argument("--rng-seed", type=int, default=0,
                    help="seed for the candidate-sampling RNG")
    ap.add_argument("--sampler", choices=["uniform", "stratified"],
                    default="uniform")
    ap.add_argument("--block-sizes", type=str, default="80,60,60,60,40")
    ap.add_argument("--quotas", type=str, default="2,3,3,3,4")
    ap.add_argument("--prior-txt", type=Path,
                    default=OUTPUTS_DEFAULT / "robust_sample_uniform.txt",
                    help="prior robust_sample txt for stratified marginals")
    ap.add_argument("--stratified-uniform", action="store_true",
                    help="for --sampler stratified, use uniform within community")
    ap.add_argument("--save-top-k", type=int, default=None,
                    help="number of top-scoring candidates to write to disk; "
                         "default is ceil(5%% of --num-samples)")
    ap.add_argument("--chunksize", type=int, default=64,
                    help="pool.imap chunksize; larger = less IPC overhead")
    ap.add_argument("--outputs", type=Path, default=OUTPUTS_DEFAULT)
    args = ap.parse_args()

    args.outputs.mkdir(parents=True, exist_ok=True)

    A, params = load_competition()
    n = A.shape[0]
    budget = params["budget"]
    print(f"network: n={n}, budget={budget}, params={params}")
    print(f"args: sampler={args.sampler}, num_samples={args.num_samples}, "
          f"num_proc={args.num_proc}")

    # Build the candidate distribution.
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

    # Farm the official evaluator across processes.
    print(f"\nscoring with {args.num_proc} processes "
          f"(chunksize={args.chunksize})...")
    scores = np.empty(args.num_samples, dtype=np.float32)
    t0 = time.perf_counter()
    with mp.Pool(args.num_proc, initializer=_init_pool,
                 initargs=(A, params)) as pool:
        pbar = tqdm(total=args.num_samples, unit="cand", unit_scale=True,
                    smoothing=0.05)
        last_summary = ""
        for i, score in enumerate(
            pool.imap(_eval_one, seed_sets, chunksize=args.chunksize)
        ):
            scores[i] = score
            if (i + 1) % 10_000 == 0 or i + 1 == args.num_samples:
                running_max = scores[:i + 1].max()
                running_mean = scores[:i + 1].mean()
                last_summary = (f"mean={running_mean:.1f}  "
                                f"max={running_max:.0f}")
                pbar.set_postfix_str(last_summary)
            pbar.update(1)
        pbar.close()
    elapsed = time.perf_counter() - t0
    print(f"\nscored {args.num_samples:,} in {elapsed:.1f}s  "
          f"({args.num_samples / elapsed:.0f} evals/s)")

    print(f"scores: mean={scores.mean():.2f}  "
          f"std={scores.std(ddof=1):.2f}  "
          f"min={scores.min():.0f}  max={scores.max():.0f}")

    if args.save_top_k is not None:
        K = max(1, min(args.save_top_k, args.num_samples))
    else:
        K = max(1, int(np.ceil(0.05 * args.num_samples)))
    top_idx = np.argpartition(-scores, K - 1)[:K]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    out_txt = args.outputs / f"farm_official_{dist_name}.txt"
    with open(out_txt, "w") as f:
        f.write(f"# top {K} of {args.num_samples} candidates "
                f"(official evaluator, deterministic)\n")
        f.write(f"# columns: score<TAB>seed_set "
                f"(comma-separated ints, length {budget})\n")
        for i in top_idx:
            seeds_str = ",".join(str(x) for x in seed_sets[i].tolist())
            f.write(f"{scores[i]:.1f}\t{seeds_str}\n")
    print(f"wrote {out_txt}")

    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200,
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(9, 5))
    lo, hi = int(scores.min()), int(scores.max())
    bins = np.arange(lo, hi + 2) - 0.5
    ax.hist(scores, bins=bins, color="#3b7dd8",
            edgecolor="white", linewidth=0.4, alpha=0.92)

    mean = scores.mean()
    median = np.median(scores)
    q05, q95 = np.quantile(scores, [0.05, 0.95])
    ax.axvspan(q05, q95, color="#3b7dd8", alpha=0.08,
               label=f"5-95% range: [{q05:.0f}, {q95:.0f}]")
    ax.axvline(mean, color="#d8543b", linestyle="--", linewidth=1.6,
               label=f"mean = {mean:.1f}")
    ax.axvline(median, color="#1a4f2c", linestyle=":", linewidth=1.6,
               label=f"median = {median:.0f}")

    stats_text = (f"min  = {scores.min():.0f}\n"
                  f"max  = {scores.max():.0f}\n"
                  f"N    = {args.num_samples}")
    ax.text(0.985, 0.6, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=9, family="monospace",
            bbox=dict(facecolor="white", edgecolor="#cccccc",
                      boxstyle="round,pad=0.4"))

    ax.set_xlabel("official score: $I(T)$ at rng_seed=12345")
    ax.set_ylabel("count")
    ax.set_title(
        f"Official evaluator farming ({dist_name}) — "
        f"{args.num_samples} candidates"
    )
    ax.set_xlim(0, 300)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    out_png = args.outputs / f"farm_official_{dist_name}.png"
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
