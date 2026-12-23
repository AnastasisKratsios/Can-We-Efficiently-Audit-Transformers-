# Paired loss ablation for the Table 3 surrogates

The supplied data contain the original stratified training sample, the endpoint test grid, the positive reference values and the original 840 mean-squared-error scores. The rerun keeps each model, initialization, minibatch stream, label precision, learning schedule and test criterion fixed. It changes how observations are weighted during training. The target remains the same probability function, F_K(p) = (1−p)^K, for K = 2, 4, …, 4096.

## Reproduce

Use Python 3.12 on x86-64 Linux with NumPy longdouble providing a 64-bit significand and the x87 exponent range. The original run and this ablation use 4,096 training examples and 4,097 test endpoints. No external data are needed.

```bash
python -m pip install -r requirements.txt
JOBS=6 python fit_relative.py
python summarize.py
```

To check the archived fits and regenerate the tables without training, run only the last command after installing dependencies. Retraining replaces relative fits and scores. The original MSE scores remain unchanged. Each worker uses a single BLAS and XGBoost thread. This run used Python 3.12.16.

## Objective and arithmetic

Write y_i for the stored positive reference in extended precision and m = min_i y_i. Compute u_i = (m/y_i)^2 and w_i = u_i / mean(u) on all 4,096 training points in extended precision before casting. The loss in exact arithmetic is

    mean_i w_i (g_i − y_i)^2 = mean_i (g_i/y_i − 1)^2 / mean_i y_i^(−2).

There is no floor, clipping, logarithmic transform or batchwise renormalization. The positive constant preserves minimizers of the unregularized real-valued objective. Rescaling the loss can affect Adam through its stabilizer and XGBoost through its split criteria. The experiment measures this particular implementation with the original training schedule.

The ReLU and Swish MLPs have an affine skip. The KAN uses cubic-spline edges. Two Chebyshev expansions define the polynomial and rational models, and uniform cubic B-splines define the spline. Adam uses binary64 labels and weights, 4,096 updates, 256 draws per batch with replacement, a cosine learning rate from 0.01 to 0.00001, moment coefficients 0.9 and 0.999 and a stabilizer of 1e−8. For replicate r = 0,…,9 the initialization seed is 100+r and the minibatch seed is 1000+r. Centered finite differences check all six weighted gradients at both nominal sizes before training.

XGBoost uses three histogram trees with 80% subsampling, zero intercept, squared-error loss, sample weights, minimum child weight 1 and seeds 10000+3r+t for rounds t = 0,1,2. Its original leaf caps are retained. Binary64 labels are stored in binary32 by XGBoost and the weights are cast directly from extended precision to binary32. A tree with l leaves stores 2l−1 real scalars. The actual number of fitted splits and leaves can be substantially smaller than the budget.

Scoring uses the extended-precision test target with no offset. A miss is |g/F_K − 1| > 1/20. Paired differences are the inverse-square fit minus the original MSE fit in percentage points, with each pair sharing K, family and seed. Standard deviations use the sample convention across ten seeds. The fixed-weight Transformer is verified separately and never trained. A grid pass cannot establish accuracy between grid points.

## Observed comparison

The original fits passed all 4,097 grid points in 177 of 840 runs. The weighted fits passed in 133. The paired miss percentage decreased for 58 fits, stayed equal for 175 and increased for 607. These are descriptive counts across a fixed sample and grid. No weighted fit passed the whole grid at K ≥ 16. At K = 8 the mean ReLU miss rate fell from 1.98% to 0.14%, while the polynomial miss rate rose from zero to 23.12%. At K = 64 the polynomial miss rate rose from 13.48% to 99.83%. The stored weights and labels were still positive at every training point for all seven models at K ≤ 64.

Inverse-square weights concentrate near p = 1/2. The effective sample size falls from 2,458.32 at K = 2 to 64.94 at K = 64, 32.40 at K = 128 and 1.15 at K = 4096. This quantity describes the distribution of sample weights. It does not measure the number of distinct observations or the contribution of residuals to the gradient.

Every XGBoost model uses 89 stored scalars through K = 64. Starting at K = 128, the three fitted trees each have a single leaf, giving three stored scalars. Once K reaches 256 in binary32 or 2048 in binary64, no sample has both a positive stored target and a positive stored weight. Every target with positive stored weight is then zero. These cases test the consequences of numerical representation. The sweep does not determine the best possible fit for any model class or provide a circuit lower bound.

## Files

- `table.csv` gives relative-loss miss percentages as means ± one sample standard deviation. A displayed zero or 100 can reflect rounding.
- `paired_summary.csv` reports the original and new mean and SD, paired changes, numbers improved/tied/worse and full-grid passes. It gives the actual scalar counts under the two objectives.
- `paired_runs.csv` pairs the two fits by model, exponent and seed and records absolute-scale RMSE as well as relative misses.
- `weight_diagnostics.csv` reports effective sample size (sum w)^2 / sum(w^2), weight concentration and cast underflow for both storage formats. Positive_both counts records with a positive stored label and a positive stored weight.
- `verified_scores.csv` uses the reloaded fitted parameters to score relative RMSE and the 129-point subset p ≤ 1/64. Use extended precision when reading these RMSE values.
- `data/relative_runs.csv` and `data/mse_runs.csv` contain the 840 scores under each loss. Columns rmse and mae are on the original output scale. Relative error columns may exceed the range of binary64.
- `data/relative_fits` contains all fitted weights, XGBoost models, and individual run CSVs. The arrays in `data/teacher_*.npz` reproduce the manuscript's training inputs, test grid and targets. The integer suffix is log2 K.
