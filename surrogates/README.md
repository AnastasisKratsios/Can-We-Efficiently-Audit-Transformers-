# A relative-error audit at matched scalar counts

The scripts reproduce Figures 2, 3, 4 and 10, Table 2 and the checks in Appendix B.5. No GPU, external data or network access is needed once the Python packages have been installed.

## Run the study

Use Python 3.12 on x86-64 Linux and a fresh virtual environment. The target generation and scoring scripts require x86-64 extended precision with a 64-bit significand in NumPy longdouble. From this directory run

~~~bash
python -m pip install -r ../requirements.txt
python teacher.py
python fit.py
python verify.py
python results.py
~~~

To inspect the saved fits without retraining, run the last two scripts. Running results.py alone requires only NumPy and Matplotlib, still on x86-64 for the extended precision, and rebuilds all plots and tables from the archived scores, including data/pointwise_128.csv. Surrogate_Study_4096.ipynb calls the same scripts. Set RETRAIN to True to repeat training. The scripts replace the outputs beside them, so use a copy for comparisons across machines.

The reported run used seven CPU workers and one BLAS thread per worker. Set the JOBS environment variable to change the worker count. The optimizer can be sensitive to numerical libraries, especially at errors close to roundoff.

OpenBLAS selects its matrix kernels from the CPU. The archived run used the AVX-512 kernels. On such a CPU, retraining with the pinned packages reproduces all fitted coefficients exactly. On other x86-64 CPUs the polynomial scores move slightly because their errors are near 1e-16. There verify.py reports how many fits moved, checks that the change is within roundoff and leaves the archived CSV files unchanged.

## Two comparisons

1. Figure 2 counts operations. For L tokens and L blocks, q = 2^(L−2) and n = 2^q. The curve L(84L−29) gives the Transformer budget. The explicit circuit uses 1 + L(q+6) to emulate the Transformer by scaling each power by 399/400. The first crossover with this circuit occurs at L = 12. Appendix B.1 treats the optimal circuit separately.
2. Figure 3 and Table 2 compare all eight models on the common target F_K(p) = (1−p)^K for K = 2^j, j from 1 to 12. The Transformer is the deterministic one-row construction S_K of Lemma A.3 used in the proof of Theorem 3.1. It has five or six blocks here. This experiment evaluates fidelity to F_K independently of the large-depth cost comparison.

The target generator evaluates (1−p)^K by j successive squarings at each working precision. It evaluates S_K independently with the normalized Newton recurrence and two-Swish readout. Results at 256 and 384 bits agree after rounding to extended precision for both functions on all 98,316 input–exponent pairs. The verification script also checks all test targets against integer powers of rational grid coordinates with a single final rounding. Repeated squaring computes F_K in exact arithmetic at cost j+5, counting one input, four gates forming 1−p and j unary squarings.

## Training and scoring

- The training set has one uniform point in each of 4,096 equal intervals of [0,1/2], with seed 20261222. The 4,097 endpoints form a disjoint test set. Each fit uses the same training inputs and power labels. There is no selection by test error.
- The two MLPs have one hidden layer and an affine skip. The KAN uses cubic spline edges. The polynomial and rational regressors use Chebyshev expansions. The single spline uses uniform cubic B-splines. These models use Adam in binary64 for 4,096 updates with batch size 256. The seeds for initialization and minibatches are 100+r and 1000+r for runs r from 0 to 9.
- XGBoost fits three trees with subsampling, using seeds 10000+3r+t for rounds t from 0 to 2. All seven methods receive binary64 training labels. At K = 2048 and 4096, 1,598 and 2,733 of the 4,096 labels round to zero. XGBoost stores these labels in binary32, giving 1,362, 2,591, 3,305, 3,690 and 3,890 zeros for K = 256, 512, 1024, 2048 and 4096, respectively. All test targets remain positive in extended precision. We use this precision to score every model with no denominator offset or clipping.
- P(K) counts nonzero Transformer coefficients. It equals 89 through K = 256 and 109 thereafter. The fitted counts match except for the two MLPs, which each use 110 scalars in the last four rows. Tree counts include fitted split thresholds and leaf values. We exclude fixed bases, knots, tree topology, hyperparameters and optimizer state. Operation counts depend separately on the architecture.
- A miss is a test point with |g(p)/F_K(p)−1| > 1/20. The reported statistic is the percentage of misses. Zero means every test point passed. For each fitted model the mean and sample standard deviation use ten fits on the same training draw. The Transformer has fixed weights and a single deterministic score. The guarantee between test points follows from Lemma A.3.
- Figure 4 compares absolute errors with the pointwise threshold F_K/20. Figure 10 compares test RMSE. At K = 128, the polynomial fits have smaller mean RMSE than the Transformer but miss approximately half the grid. All ten pass throughout the tested part of [0,1/8) and fail throughout the tested part of [3/8,1/2]. The same comparison restricted to [0,1/64] at K = 2048 and 4096 uses the original fits without retraining. All 129 test targets in that region are in the normal binary32 range. The test alone cannot remove the effect of rounded training labels. A failed fit alone cannot give a lower bound on optimal circuit cost.

## Files and checks

- data/teacher_j.npz stores train, test, ytrain and ytest for the power target and transformer_train and transformer_test for the constructed model. The suffix j is log2 K. The file data/teacher_checks.csv records precision checks and the deterministic scores.
- data/fits holds all fitted coefficients and native XGBoost JSON models with per-run scores. The index order follows fit.py. The script also checks the analytic gradients against centered finite differences before training.
- data/runs.csv contains 840 fitted-model scores. The fields miss, miss_pct and pass_grid give the number of grid violations, the percentage of violations and the indicator of zero violations.
- verify.py reloads the weights, scores every fit, and checks the scalar counts. For each fitted polynomial it repeats evaluation via Clenshaw's recurrence at 256 bits with the same stored coefficients, rounding the results to binary64 for scoring.
- data/polynomial_precision.csv contains paired precision scores. The left and right counts are the numbers of misses and test inputs in [0,1/8) and [3/8,1/2] for each binary64 fit.
- data/subset_scores.csv gives the 129-point diagnostic for each of the 840 fits. data/pointwise_128.csv records all 4,097 inputs, reference powers, tolerances, Transformer absolute errors, mean and range of the ten polynomial absolute errors, and numbers of misses at K = 128.
- results/table.csv reproduces the percentages in Table 2. Each cell for a fitted model has its mean and sample SD. A displayed mean of 100.00 can reflect rounding. Use summary.csv or runs.csv for unrounded numbers.
- results/summary.csv contains twelve rows for each of eight models. P(K) gives the budget and scalars the actual count. The Transformer has runs = 1, with the deterministic values in the mean fields and blank standard deviations and training loss. The pass count passed_all is the number of full-grid passes. All scored RMSE and relative errors refer to the positive extended-precision F_K values. Some individual relative errors exceed the binary64 range. Read those CSV columns as strings or use numpy.longdouble to preserve the values.
- results also contains vector PDF and PNG plots and LaTeX tables. The main paper includes miss_pct.tex inline and uses the RMSE chart. The optional rmse.tex table is wider and may need resizing. The tables use booktabs, a 1 pt tabcolsep and the theorem label thm:parallel_decompilation.
