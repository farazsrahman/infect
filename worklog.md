____

### May 5th, 2026

There are a lot of things to try here. First thing to do is get some good visualization + baselines running. Prof. Provided some in `example_submission.py`, but there are not visuals of the actual graph it self or the spread dynamics. We can use some good old NetworkX and MatPlotLib to do this. Building out in `plot_network.ipynb`. 

This gives us the following image!
![[competition_network.png|600]]

Ok, so very clearly, there are 5 communities, giving us a starting point for solving subproblems / measuring what algorithms do. 

Also the degrees are not distributed according to a power-law. In fact they look normal!
![[outputs/degree_distribution.png|600]]

I don't know if it makes sense to try to over-index on all this to pick nodes, but perhaps this is useful background knowledge to have to understand what various methods are doing. 

The second thing, worth doing is enumerating the categories of methods we can use to generate a solution
- Heuristics (Given)
	- Top by Degree
	- Top by Eigen-centrality
	- Top by Betweenness Centrality
- Sampling
	- Uniform Distribution
	- Sampling based on Heuristics (e.g. Boltzmann sample from respective centrality measure)
	- Learn a Generative Model on the "Good" Solutions
- Optimization 
	- Greedy Local Optimization
		- Learn a Value Function on Edits?

Another list of ideas to keep in mind is the metrics we can use to measure a solution (or distribution over solutions). 
- Evaluation 
	- Number infected after 10 steps
- SIR
	- Max number infected
	- Time-step of max infections
	- Infected + Recovered (total once infected)
- Distribution
	- Fraction of each community infected (ever / at t=10)

In order to evaluate distributions **very** quickly, I added some smart batching functionality in `evaluator.py` that can eval at a rate of evaluation. On my intel mac, I get a rate peaking ~10,000 evaluations per second. See scaling with batch size in.
![[intel_cpu_eval_profiling.png|500]]


Ok, this is all quite great! But how about we get to evaluating some methods!

I think the first thing to do would seeing how uniform samples from the population stack up....
It seems it stacks up very well! This code is in `uniform_sample_study.py`.

![[100000uniform_perf_single_seed.png|400]]

One thing to note here is that these were NOT eval's on the original seed so the performance might be brittle. i.e. the top-performers may be no better than the average on a *different seed* we can test this out, by taking the top 1000 performers and seeing if they perform any better (even incrementally than the original distribution)

![[regression_to_mean.png|500]]

Our suspicion is confirmed! :(. Looks like these are not structurally better nodes but rather just ones or which the evaluator seed is a lucky batch...


### May 8th, 2026 

Continuing to deal with the robustness issue from last time, we should add some robustness by taking sampling ~5 seeds in the batch evaluator and plotting the histogram of average spread. This will give us a better sampling of the nodes that are structurally good as opposed to just "lucky". We should plot a histogram of the median eval. 

%% Do not replace the single seed cell, I want to keep this so we can see how the distribution tightens up when we enforce robustness. Please do this new type of "robust sampling", and then follow up with a plot of the robust vs. non-robust approach let `N_SEEDS=5` be a editable. %%


I got `robust_sample.py` a script that just does the seed-wise robust sampling to go brrr on Trebuchet. Here is a histogram for the seeds that perform well over 100 seeds! I sampled 100 million candidates. 
![[robust_sample_100M.png]]


Ok, the main thing I am curious about is this, how easy is it improve on the Uniform distribution? I.e. can we parameterize a new distribution that samples from the "better" nodes. The most naive thing to do is use the marginal from the robustly sampled group. 

Let's start by plotting the frequency chart of the nodes. 

NOTE: Let's use random-seeds and node-seeds to clarify what we are referring to as "seed"...


WOW, it seems like the frequency pretty much exactly breaks down by community.  Perhaps there is a lot of uniformity in the structure between nodes within a community?

![[robust_sample_freq_plot.png|500]]

If sample from these frequencies independently for each node in the 15, we can (slightly) improve our distribution-wide performance! More than the average moving up, there is clearly more weight on the right tail :)

![[freq_weighted_improvement.png|400]]

I did a couple of things next, and I'll add plots rapid fire... The first involved figuring out second-order correlations. That is, what are the co-occurrences of pairs of nodes. Do any two nodes show up together very frequently? Do some nodes show up very infrequently with each other? We can analyze this by computing the "pair-wise lift" of the distribution. Suppose $S$ is our sampled node-seed if $\hat p(x, y \in S)$ is the probability that $(x, y)$ show up together in a node-seed, then the pair-wise lift is 
$$\frac{\hat p(x, y)}{\hat p (x) \cdot \hat p(y)} = 2^{D_{KL}\left({\hat p(x, y)}||{\hat p(x) \hat p (y)}\right)}$$
If the value is $\approx 1$ then the co-occurrence of the seeds are approximately that as if they were sampled from the marginals. If the value is $<1$ then they show up less frequently than the product of marginals. We can see the spread of the pair-wise lift splits into two distinctive groups:
![[pairwise_lift_spread.png]]

The samples of pairs within the same community show up less often with each other than the pairs *within* community, and it is a very clean distinction. This suggests that ensuring a even split amongst communities is important for a node-seed to be good. We can see that using a stratified sampling approach where a fixed 2, 3, 3, 3, 4 nodes are selected from communities 1-5 respectively.

![[uniform_weighted_gibbs_compare.png|400]]
![[gibbs_stratified.png|400]]

So sampling $(2, 3, 3, 3, 4)$ nodes is a pretty simple way to get better seeds! There does not seem to be anything else to glean from the pairwise patterns. Maybe higher order co-occurences matter? In any case, we should worry about them later. Now we are at a point where it is worth farming the official evaluator for a good seed.


### May 9th, 2026

**Last Question**

I added a `farm_official.py` script that samples from the stratified marginal to look for good candidates. I am going to let it run for an hour I scaled from 100,000 -> 1,000,000 -> 10,000,000 and found improvements in the max as 127 -> 144 -> 146. There are clear diminishing returns on OOM of search.

The last question that I think is worth asking for the main bul of the project is this: are there lucky nodes vs. robust nodes. i.e. is the distribution of node-seeds with high rng-seed variance *different* then the distribution of node-seeds that are robust with low-variance. 

My hypothesis is no, but we should verify this, I think it is the last piece in the puzzle to verify that that farming is the smartest thing to do.

**Organization**

I want to be able to build on this repo to work on other (i.e. non-competition graphs). This seems like a good benchmark for combinatorial optimization.

- [x] Organized notebooks
- [ ] 


