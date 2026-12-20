# AGILE

MATLAB implementation of [Fast and Robust Multi-View Multi-Task Learning via Group Sparsity](https://doi.org/10.24963/ijcai.2019/485) by Lu Sun, Canh Hao Nguyen and Hiroshi Mamitsuka, IJCAI 2019.

AGILE learns a weight matrix `Theta = W + H` from labeled and unlabeled examples. The two components capture shared features and task-specific view structure.

[2019 source](https://github.com/futuresun912/AGILE/tree/87ffc6dffd0828135e760351c944d6e5e1c1089d) · [Paper checks](CLAIMS.md) · [Checks](https://github.com/futuresun912/AGILE/actions/workflows/solver.yml) · [Prediction guide](PREDICTION.md) · [Benchmarks](BENCHMARKS.md)

## Quick start

Open the repository root in MATLAB or GNU Octave. The tests and demos generate their own data. No compiled extension is required.

```matlab
test_AGILE           % solver, preprocessing and evaluation checks
test_prediction      % model selection and inference checks
demo_exp             % synthetic classification with held-out examples
demo                 % recover W and H, with plots in a desktop session
```

Run one repository at a time. AGILE and SPLIT share some script names and have different versions of `utils/standardize.m`.

## Fit the paper model

Use a T-by-V cell array for each of `X`, `U` and `Xtest`. Each row is one task and each column one view. Align rows across views within a task. Tasks may have different sample counts. Keep each view's width fixed and use `zeros(0,d)` for an empty unlabeled view of width d. Each `y{t}` is a column of training targets.

```matlab
addpath('utils')
opts = struct('alpha',1,'beta',1,'gamma',1,'flagEta','line', ...
    'nIter',500,'absTol',1e-5,'flagRC',true);
[X,U,Xtest] = standardize(X,U,Xtest);
[theta,stats] = AGILE_train(X,U,y,opts);
[labels,scores] = AGILE_test(Xtest,theta,opts);
disp(stats.status)
```

The optional standardization fits each view on labeled and unlabeled **training** rows and adds a bias. Classification uses −1 and +1. Set `flagRC=false` for real-valued regression. Check `stats.feasibility` and `stats.stationarity` when the iteration limit is reached.

## Limit the number of original features

Use [`AGILE_sparse`](AGILE_sparse.m) for aligned classification tasks. Here L, U, V and Xtest are 1-by-view cell arrays of raw inputs. The rows of `Y` and `Yv` contain the −1/+1 labels for training and validation respectively. Supply unlabeled training rows in `U`, with zero rows if unavailable. Keep the test rows separate.

```matlab
addpath('utils')
opts = struct('maxFeatures',max(1,floor(0.30*sum(cellfun('size',L,2)))));
[model,report] = AGILE_sparse(L,U,Y,V,Yv,opts);
small = cellfun(@(x,j) x(:,j),Xtest,model.columns,'UniformOutput',false);
[labels,scores] = AGILE_predict(model,small,'selected');
disp(report.final(report.selected).active)
```

This example uses at most 30% of the original columns, rounded down with a minimum budget of one. You can also pass all columns to `AGILE_predict(model,Xtest)`. The [sparse selection guide](TUNING.md#original-feature-budgets) explains which counts and validation scores are protected. The standard classifier search below has no raw feature limit.

## Select a classifier

For aligned binary tasks, [AGILE_select](AGILE_select.m) uses validation data to choose one model. [AGILE_predict](AGILE_predict.m) applies its saved transforms and thresholds. The optional feature maps, parameter grid and calibration extend the paper's input and decision pipeline. The full search trains 12 candidates. See the [worked example and controls](PREDICTION.md).

## Optional tuning

[AGILE_tune](AGILE_tune.m) selects a stopping point on the validation set. Start from ridge coefficients or compare a zero start, ridge and approximate lasso. For automatic regularization search, enable Optuna in the [tuning guide](TUNING.md). The default tests, solvers and checkpoint selection run without Python.

## Repository layout

| Location | Purpose |
| --- | --- |
| [AGILE_train.m](AGILE_train.m), [AGILE_test.m](AGILE_test.m) | Core solver and task-specific prediction |
| [utils/](utils/) | Proximal operators, scaling and synthetic data |
| [eval/](eval/), [agile_metrics.m](agile_metrics.m) | Task-cell metrics and aligned matrix metrics |
| [tests/](tests/) | Regression checks behind the public test commands |
| [benchmark_AGILE.m](benchmark_AGILE.m), [benchmark_prediction.m](benchmark_prediction.m) | Training time and paired prediction experiments |
| [benchmark_tuning.m](benchmark_tuning.m) | Compare stopping and initialization on NUS-Object |
