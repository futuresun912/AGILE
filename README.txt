AGILE | Fast and Robust Multi-View Multi-Task Learning via Group Sparsity
Lu Sun, Canh Hao Nguyen and Hiroshi Mamitsuka
IJCAI 2019, pp. 3499-3505. https://doi.org/10.24963/ijcai.2019/485

Run demo.m to visualize weight recovery on synthetic data.
Run demo_exp.m for a synthetic classification or regression example.
For the public interfaces, see help AGILE_train and help AGILE_test.
The original release is available at commit 87ffc6d.

Solver notes
------------
The model, prediction rule and demo hyperparameters are unchanged.
AGILE_train uses the accelerated linearized ADMM updates from the paper.
It applies the data operators by task and view, reuses their products and
periodically recomputes them to limit roundoff. The line search includes
the cross term in the joint update of W and H. Momentum restarts when the
objective rises above roundoff. Set opts.restart = false to disable this.
These safeguards can change the iterates relative to the 2019 release.

opts.flagEta = 'line' selects backtracking. For 'fix', supply a positive
opts.eta. Set opts.absTol = 0 to run a fixed number of iterations.
For positive tol = opts.absTol, the stopping test requires an objective
change <= tol * max(1, previous objective) and both relative feasibility
and stationarity residuals <= sqrt(tol). The latter use the current dual
variable and subgradients from the two proximal updates.

STATS.Fval has one column per completed iteration. Its rows are the squared
loss (including 1/2), three weighted penalties in alpha/beta/gamma order,
and the full objective from Eq. (6). STATS.time retains CPU seconds.
STATS.wallTime reports elapsed seconds. Also inspect STATS.status
('converged' or 'maxIter'), iterations, feasibility, stationarity, eta,
backtracks and restarts. A run reaching maxIter may need a larger budget.

Reproducible checks
-------------------
Run test_AGILE from this folder in MATLAB or GNU Octave.
Run benchmark_AGILE to time one seeded synthetic split. To compare against
the original implementation, use a separate checkout of commit 87ffc6d
and run benchmark_AGILE('/absolute/path/to/original') from this folder.
The benchmark fits scaling on training rows only, shares the same data
and penalties between versions, and times equal iteration budgets before
a separate run with normal stopping. Timing depends on BLAS and hardware.

Prediction on real data
-----------------------
For aligned multi-view classification, see PREDICTION.md. AGILE_select
chooses a single model on validation data and AGILE_predict applies it to
new examples. Run test_prediction for toolbox-free checks, or run
benchmark_prediction('emotions','data',101:105) with emotions.mat in data.
The original solver and demo entry points remain available.
