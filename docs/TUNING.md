# Validation-based tuning for AGILE

[Quick start](../README.md) · [Prediction guide](PREDICTION.md) · [Benchmarks](BENCHMARKS.md)

Use [AGILE_tune](../AGILE_tune.m) to refine an aligned binary classifier. It keeps the feature map and target offset from the grid winner. Only the training and validation partitions enter the call. Save the whole selected model for inference.

For predictive comparisons, leave `maxFeatures` unset. AGILE applies the group penalties to W and H throughout training. It allows every row of Θ = W + H to contribute to prediction. See [measuring group sparsity](CLAIMS.md#measuring-group-sparsity) for the corresponding diagnostics. The [optional deployment budget](#original-feature-budgets) covers applications that must limit input columns.

## Start with one fit

Use 1-by-V cells of views `L` and `V` for labeled training and validation. Keep rows aligned across views. Each column of `Y` or `Yv` holds one task with labels −1 and +1. Use the same unlabeled training views in `U` as in the selector. If a view has no unlabeled rows, supply an empty matrix with the correct width.

```matlab
setup_AGILE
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
setup_AGILE
best = report.final(report.selected);
disp(best.trace)           % validation results at each reached checkpoint
disp(model.iteration)      % retained weights
disp(best.steps)           % iterations actually run for this finalist
disp(report.totalSteps)    % all screens and finalists, excluding the grid
```

For example, with checks at 20, 40 and 80, two ties after an initial best at 20 stop the solver at 80 and return the weights from 20. The search can take more work than a single full fit even when the retained checkpoint is early.

## Optional Optuna search

The [Python helper](../scripts/optuna_suggest.py) needs Optuna in the environment used by MATLAB’s `system` command. Install it with `python3 -m pip install optuna==4.5.0` or use `python` on Windows. The tests in [tests/](../tests/README.md) include an optional end-to-end check.

```matlab
setup_AGILE
opts = struct('trials',8,'screen',20,'seed',601);
opts.starts = {'cold','ridge'};
[model,report] = AGILE_tune(base,L,U,Y,V,Yv,opts);
```

Optuna TPE proposes independent log-scale multipliers between 0.04 and 4 for α, β and γ. Trial zero uses the original values. Each proposal is evaluated at the same screening budget for every requested start. Their mean validation score goes to the sampler. Each start advances the original configuration and its strongest alternative to final training. Screening uses the terminal score. Finalists use the stopping rule above. All features and labels remain in MATLAB or Octave. The helper receives only the seed and validation scores and replays a short in-memory study on each call.

## Initialization details

[Warm-start coefficients](../utils/warm_proxy.m) use only transformed labeled training rows. Let D be the concatenated training views divided by the number of views. For half the squared residual loss, ridge uses λ = 0.1 ‖D‖²_F / min(n,d). Approximate lasso runs 32 accelerated proximal iterations with a shared L1 penalty of 0.03 max |DᵀY|, using the training targets after subtracting the model offset. Each proxy is computed once per tuning call.

`cold` means zero initialization. A warm start divides the proxy coefficients between the shared and view-specific components. It initializes the auxiliary constraints consistently and keeps the dual variable at zero. The low-level `initWShare` option controls the fraction assigned to the shared component (default 0.5).

For low-level use, pass a features-by-tasks coefficient matrix in `opts.initTheta` to [AGILE_train](../AGILE_train.m). Use `opts.checkpoints` to record selected weights in `stats.checkpointTheta`, indexed by `stats.checkpoints`. With a nonempty checkpoint list, `opts.stopFcn(theta,k)` can return a logical scalar to stop at a nonterminal checkpoint. Training returns the last iterate. The tuner handles restoring the best one. A callback declared with three arguments receives `(theta,k,factors)` and can inspect `factors.W` and `factors.H` at that checkpoint. Use the factors from the iteration that produced a reported score when measuring group support.

## Reproduce the NUS-Object comparison

After [preparing NUS-Object](BENCHMARKS.md), run the following command on the directory with the official Train files. Omit the third argument for the three comparisons without Python.

```matlab
setup_AGILE
results = benchmark_tuning(folder,601:605,8);
```

Candidate 12 from the [selection grid](PREDICTION.md) fixes the unit-normalized Gaussian landmark map. The penalties are scaled from training gradients and the unlabeled row count. The iteration limit is 500. The four comparisons are zero start to the native stop, zero start with early stopping, ridge with early stopping, and an eight-trial search with both starts and 20 screening steps.

The benchmark assigns 30% of groups to labeled training, 20% to validation and 20% to testing. The remaining 30% supply unlabeled training views. It uses 10,370 filtered Train examples with at least one of the seven retained labels. It never trains or selects on the official Test set. Seeds are reproducible within a fixed runtime. MATLAB, Octave and BLAS variants can produce different splits or numerical trajectories.

## Original feature budgets

Start with the [compact example](../README.md#limit-the-number-of-original-features). [`AGILE_sparse`](../AGILE_sparse.m) goes directly to an original-coordinate fit, without a grid search. AGILE candidate 6 uses per-column standardization fitted on labeled and unlabeled training rows. The default challenger starts from ridge. Use the third output for the terminal cold reference under the same budget.

1. Fit the reference until the native stop or the step cap (500 by default). The terminal fit may still have a large residual. The first entry in `report.final` describes this fit.
2. Before masking any weights, count nonzero rows of Θ, nonzero rows of W and nonzero task–view blocks of H. Count exact nonzeros and exclude per-view bias rows. In this optional mode, the default `preserveFactors=true` requires every count at an accepted checkpoint to be no larger than its reference value. This bounds counts only. The selected features can change.
3. Retain at most `maxFeatures` columns across views and at most the reference's native row count. Rank rows by the Euclidean norm of Θ across tasks in standardized coordinates. Bias terms remain. A lower limit adds a post-fit mask to the predictor, outside the paper objective. With no limit specified and the default factor check, accepted predictors retain all their native active rows.
4. Calibrate and score the resulting predictor on separate validation rows. The default `guard=true` requires at least the reference accuracy and, when defined, AUC. Rank eligible checkpoints by their sum, retaining the earlier candidate on ties. The reference is always available. These criteria give no lower bound on test scores.

Inspect `report.countNames`, `report.final(report.selected).counts` (before masking), `.active` (deployed columns), `.trace` and `.eligible`. `model.columns` lists the required raw indices in each view. Keep an n-by-0 matrix for a view with no retained columns. Per-view intercepts allow zero active features. This reduces the input width for inference. Training and stored parameter arrays still use the full width.

To compare starts, set `opts.starts = {'cold','ridge','lasso'}`. Optuna is optional. Setting `preserveFactors=false` relaxes the native support checks while keeping the column budget. Setting `guard=false` relaxes the validation checks. For direct use of `AGILE_tune`, pass `maxFeatures` and explicitly set `guard=true` to enable both protections on a compatible map. Maps that mix raw coordinates cannot use this budget.

### Paired evaluation

```matlab
setup_AGILE
[X,Y,g] = agile_dataset('object',folder);
free = benchmark_sparse(X,Y,g,941:943,1);
limited = benchmark_sparse(X,Y,g,941:943,0.30);
```

Use `'fox'` for FOX and `'caltech'` for Caltech101-20, setting `folder` to the directory containing the corresponding files. [Data instructions](BENCHMARKS.md) describe the main datasets. [benchmark_sparse](../benchmarks/benchmark_sparse.m) partitions groups into 30% labeled training, 30% unlabeled training, 20% validation and 20% test. FOX groups identical images and applies its label-free descriptor filter to the whole corpus. NUS-Object uses the filtered Train pool. These new splits differ from the paper experiments.

Seeds 941–943 gave these three-split means on GNU Octave 9.4 with one BLAS thread. Each cell pairs test AUC and accuracy. The reference uses the same limit as the selected model. A 100% limit leaves native zeros intact. The last column counts runs in which a challenger replaced the reference.

| Dataset | Limit | Mean selected / total | Reference AUC / ACC | Selected AUC / ACC | Replacements |
| --- | ---: | ---: | ---: | ---: | ---: |
| FOX | 100% | 2724.7 / 3458.0 | 0.98141 / 0.94577 | 0.98140 / 0.94577 | 1/3 |
| FOX | 30% | 1037.0 / 3458.0 | 0.98092 / 0.94167 | 0.98092 / 0.94167 | 0/3 |
| Caltech101-20 | 100% | 2923.7 / 3766.0 | 0.99839 / 0.96688 | 0.99841 / 0.97036 | 1/3 |
| Caltech101-20 | 30% | 1129.0 / 3766.0 | 0.99874 / 0.96775 | 0.99874 / 0.96775 | 0/3 |
| NUS-Object | 100% | 570.0 / 634.0 | 0.85296 / 0.87409 | 0.85303 / 0.87420 | 1/3 |
| NUS-Object | 30% | 190.0 / 634.0 | 0.83697 / 0.86807 | 0.83791 / 0.86851 | 1/3 |

The ridge challenger replaced the reference in four of 18 runs. At the lower budget, NUS-Object lost about 0.015 test AUC compared with a 100% budget under the same support checks. The checks compare fits at the same budget. They do not require preservation of unrestricted scores.
