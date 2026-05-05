==========================================================
EPIDEMIC SPREADING COMPETITION
==========================================================

OVERVIEW
--------
Pick 15 seed nodes from a 300-node network so that the largest
possible audience is *actively engaged* (currently infected) after
10 discrete time steps of stochastic SIR dynamics.

This models the spread of an idea where people lose interest over
time. Spreading too narrowly leaves most communities cold. Spreading
too fast in one place burns out before the deadline. To win, your
seeds need to ignite the network *in sync* so that every cascade
crests at the same step T.

The simulation uses a fixed random seed, so identical submissions
always produce identical scores. You can run the evaluator locally to
test as many strategies as you like before submitting.


THE COMPETITION AT A GLANCE
---------------------------
  Network:      300 nodes; 5 communities of sizes [80, 60, 60, 60, 40]
  Structure:    bottleneck SBM — communities are densely connected
                internally (p_in = 0.4), with exactly 2 bridge edges
                between every pair of communities
  Budget:       k = 15 seed nodes
                (must be exactly 15, distinct, in [0, 300))
  Horizon:      T = 10 discrete time steps
  Dynamics:     Synchronous discrete-time stochastic SIR
                  - infection: each I node tries to infect each S
                               neighbor with probability beta = 0.03
                               per step
                  - recovery:  each I node recovers with probability
                               delta = 0.20 per step
  RNG seed:     12345 (fixed; deterministic given the same submission)
  Score:        I(T=10) — number of nodes still in the I (infected,
                "actively engaged") state at step 10. Higher is better.


PACKAGE CONTENTS
----------------
  competition_network.npz   the network and parameters (do not edit)
  evaluator.py              the official evaluator
  example_submission.py     a runnable starter file (edit this)
  plot_dynamics.py          visualizes S/I/R curves for the baselines
  readme.txt                this file


REQUIREMENTS
------------
Python 3.9 or newer, plus:

    numpy >= 1.20
    networkx >= 2.6
    matplotlib >= 3.4
    pandas >= 1.3

Install with:

    pip install numpy networkx matplotlib pandas


QUICK START
-----------
1. Unzip the package and `cd` into the resulting directory.

2. Sanity-check the install:

       python evaluator.py

   You should see:

       Loaded competition network: n=300, edges=3693
       Parameters: {'beta': 0.03, 'delta': 0.2, 'budget': 15,
                    'horizon': 10, 'rng_seed': 12345}

3. Run the example submission to see baseline scores:

       python example_submission.py

   Expected output (your machine should match exactly):

       Baseline scores (higher I(T) = larger live audience at horizon):
         degree   : I(T) = 32
         eigvec   : I(T) = 33
         betweennes: I(T) = 108

       My submission I(T): 108

4. (Optional) Visualize the four baselines' S/I/R trajectories:

       python plot_dynamics.py

   This writes outputs/dynamics_plot.png and outputs/dynamics_summary.csv.


DEVELOPING YOUR STRATEGY
------------------------
Open `example_submission.py` and replace the body of `my_strategy`:

    def my_strategy(A, k):
        # A is a 300x300 numpy array (the adjacency matrix).
        # k = 15 is the number of seeds you must return.
        # Return a Python list of 15 distinct ints in [0, 300).
        return [...]

Score any candidate list directly:

    from evaluator import evaluate
    score = evaluate(my_seed_list)   # returns I(T=10)

For richer feedback, including the full S/I/R trajectory:

    from evaluator import evaluate_with_history
    score, final_state, history = evaluate_with_history(my_seed_list)
    # history["t"], history["S"], history["I"], history["R"]
    # are arrays of length T+1 = 11.


WHAT MAKES A GOOD STRATEGY
--------------------------
The 5 communities have very different epidemic dynamics in isolation
(per-community internal R0 ranges from supercritical in the size-80
block to subcritical in the size-40 block). The 20 bridge edges are
the only paths between them.

The score I(T) rewards strategies that satisfy two things at once:

  (a) seed in *every* community, so all 5 internal cascades start
      simultaneously,

  (b) keep the cascades alive at step T = 10 (rather than have them
      crest at step 5 and decline).

A few baseline behaviors to study:

  - degree-based selection piles all 15 seeds into the largest
    community (where the highest-degree nodes live). That community
    saturates and recovers by t=5; the others are barely touched.
    Score: 32.

  - eigenvector centrality localizes on the densest community and
    suffers the same fate. Score: 33.

  - betweenness centrality picks the bridge nodes — every community
    has bridges, so all 5 cascades start in lockstep and crest right
    at T=10. Score: 108.

  - random scatter gets some seeds into every community on average,
    but the unequal-size communities and the stochastic dynamics make
    the peak time noisy. Single-seed score: 44; 50-seed mean: ~83;
    best of 50: 114.


SUBMISSION FORMAT
-----------------
Submit your final selection as a Python list of 15 distinct integers,
each in [0, 300). Example:

    my_seeds = [72, 134, 16, 75, 200, 83, 140, 65, 246, 28,
                105, 250, 175, 40, 222]

Always verify before submitting:

    from evaluator import evaluate
    print(evaluate(my_seeds))   # must run without errors


TROUBLESHOOTING
---------------
"FileNotFoundError: competition_network.npz"
    Run scripts from the directory containing the .npz file. The
    evaluator looks for it next to evaluator.py.

"ValueError: Submission must contain exactly 15 nodes"
    Your list is the wrong length. It must contain exactly 15 entries.

"ValueError: Submission contains duplicate node indices"
    Two entries are the same. Deduplicate, then refill to 15.

"ValueError: Node indices must lie in [0, 300)"
    All entries must be integers between 0 and 299 inclusive.

My scores differ from the reference values in this readme.
    The simulation is deterministic given the saved RNG seed.
    Most likely causes:
      - Outdated competition_network.npz: re-extract from the zip.
      - Old numpy: this evaluator was tested with numpy >= 1.20
        (default_rng / Generator API). Upgrade with
        ``pip install -U numpy``.
      - You modified evaluator.py or sir_simulator.py. Replace them
        from the original zip.

The script hangs / takes forever.
    A normal evaluator call returns in well under a second on the
    n=300 network. If it hangs, you almost certainly passed a
    malformed adjacency matrix or seed list. Run
    ``python evaluator.py`` first to confirm the package loads
    cleanly.

Can I average over multiple RNG seeds?
    No. The competition score is deterministic at the *fixed* seed
    baked into competition_network.npz. If you want to study
    sensitivity to the noise, you can re-create the simulator with a
    different ``rng_seed`` argument in your own analysis code, but the
    submission will be scored exactly as the evaluator reports.

Can I look at the network structure?
    Yes. Loading is straightforward:

        from evaluator import load_competition
        A, params = load_competition()
        # A is a 300x300 symmetric 0/1 numpy array.

    For visual exploration, networkx + matplotlib work well:

        import networkx as nx, matplotlib.pyplot as plt
        G = nx.from_numpy_array(A)
        nx.draw(G, node_size=20)
        plt.show()


GOOD LUCK.
