# Validation-based tuning for AGILE

[Quick start](README.md) · [Prediction guide](PREDICTION.md) · [Benchmarks](BENCHMARKS.md)

Use [AGILE_tune](AGILE_tune.m) to refine an aligned binary classifier. It keeps the feature map and target offset from the grid winner. Only the training and validation partitions enter the call. Save the whole selected model for inference.

## Start with one fit

Use 1-by-V cells of views `L` and `V` for labeled training and validation. Keep rows aligned across views. Each column of `Y` or `Yv` holds one task with labels −1 and +1. Use the same unlabeled training views in `U` as in the selector. If a view has no unlabeled rows, supply an empty matrix with the correct width.

```matlab
addpath('utils')
base = AGILE_select(L,U,Y,V,Yv);
opts = struct();
opts.starts = {'ridge'};
[model,report] = AGILE_tune(base,L,U,Y,V,Yv,opts);
[labels,scores] = AGILE_predict(model,Xtest);
[auc,acc,detail] = agile_metrics(Ytest,scores,model.threshold);
```

Choose a tuning policy before evaluating `Xtest`. Use the exact training and validation data and row order that produced `base`. The initial selector has its own training cost. Once the mapping and base configuration are known, the one-start call above performs one additional fit.

To compare all starts, omit `opts` or set `opts.starts = {'cold','ridge','lasso'}`. To use only the terminal iterate, set `opts.checkpoints = []`. The original train, select and predict entry points retain their defaults.

## Stopping and selection

At each checkpoint the tuner recalibrates the decision threshold for validation accuracy. Its score is macro AUC plus binary accuracy, with accuracy alone if no task has both classes. It keeps the earliest best checkpoint and stops after two successive checks without improvement. A native solver stop or the iteration cap also ends a fit. The terminal iterate is always evaluated once. Ties between fits favor the first fit.

| Option | Default | Purpose |
| --- | --- | --- |
| `starts` | `{'cold','ridge','lasso'}` | Ordered subset of initializations |
| `cap` | 500 | Maximum iterations per finalist |
| `checkpoints` | 20, 40, 80, 160, 320, 640 below the cap | Iterations to evaluate in each final fit |
| `patience` | 2 | Consecutive checks without a better score. Zero continues to the native stop while still selecting a checkpoint |
| `guard` | `false` | Require both validation metrics to match or exceed those of the first finalist at its best checkpoint |
| `trials` | 0 | Zero disables search. Use 2–100 to include the original penalties and new proposals |
| `screen` | Smaller of 40 and the cap | Iteration limit for screening each proposal |
| `seed` | 101 | Sampler seed offset by 991 |

```matlab
best = report.final(report.selected);
disp(best.trace)           % validation results at each reached checkpoint
disp(model.iteration)      % retained weights
disp(best.steps)           % iterations actually run for this finalist
disp(report.totalSteps)    % all screens and finalists, excluding the grid
```

For example, with checks at 20, 40 and 80, two ties after an initial best at 20 stop the solver at 80 and return the weights from 20. The search can take more work than a single full fit even when the retained checkpoint is early.

## Optional Optuna search

The [Python helper](optuna_suggest.py) needs Optuna in the environment used by MATLAB’s `system` command. Install it with `python3 -m pip install optuna==4.5.0` or use `python` on Windows. The tests in [tests/](tests/README.md) include an optional end-to-end check.

```matlab
opts = struct('trials',8,'screen',20,'seed',601);
opts.starts = {'cold','ridge'};
[model,report] = AGILE_tune(base,L,U,Y,V,Yv,opts);
```

Optuna TPE proposes independent log-scale multipliers between 0.04 and 4 for α, β and γ. Trial zero uses the original values. Each proposal is evaluated at the same screening budget for every requested start. Their mean validation score goes to the sampler. Each start advances the original configuration and its strongest alternative to final training. Screening uses the terminal score. Finalists use the stopping rule above. All features and labels remain in MATLAB or Octave. The helper receives only the seed and validation scores and replays a short in-memory study on each call.

## Initialization details

[Warm-start coefficients](warm_proxy.m) use only transformed labeled training rows. Let D be the concatenated training views divided by the number of views. For half the squared residual loss, ridge uses λ = 0.1 ‖D‖²_F / min(n,d). Approximate lasso runs 32 accelerated proximal iterations with a shared L1 penalty of 0.03 max |DᵀY|, using the training targets after subtracting the model offset. Each proxy is computed once per tuning call.

`cold` means zero initialization. A warm start divides the proxy coefficients between the shared and view-specific components. It initializes the auxiliary constraints consistently and keeps the dual variable at zero. The low-level `initWShare` option controls the fraction assigned to the shared component (default 0.5).

For low-level use, pass a features-by-tasks coefficient matrix in `opts.initTheta` to [AGILE_train](AGILE_train.m). Use `opts.checkpoints` to record selected weights in `stats.checkpointTheta`, indexed by `stats.checkpoints`. With a nonempty checkpoint list, `opts.stopFcn(theta,k)` can return a logical scalar to stop at a nonterminal checkpoint. Training returns the last iterate. The tuner handles restoring the best one.

## Reproduce the NUS-Object comparison

After [preparing NUS-Object](BENCHMARKS.md), run the following command on the directory with the official Train files. Omit the third argument for the three comparisons without Python.

```matlab
results = benchmark_tuning(folder,601:605,8);
```

Candidate 12 from the [selection grid](PREDICTION.md) fixes the unit-normalized Gaussian landmark map. The penalties are scaled from training gradients and the unlabeled row count. The iteration limit is 500. The four comparisons are zero start to the native stop, zero start with early stopping, ridge with early stopping, and an eight-trial search with both starts and 20 screening steps.

The benchmark assigns 30% of groups to labeled training, 20% to validation and 20% to testing. The remaining 30% supply unlabeled training views. It uses 10,370 filtered Train examples with at least one of the seven retained labels. It never trains or selects on the official Test set. Seeds are reproducible within a fixed runtime. MATLAB, Octave and BLAS variants can produce different splits or numerical trajectories.
