# AGILE

MATLAB implementation of [Fast and Robust Multi-View Multi-Task Learning via Group Sparsity](https://doi.org/10.24963/ijcai.2019/485) by Lu Sun, Canh Hao Nguyen and Hiroshi Mamitsuka, IJCAI 2019.

AGILE predicts with `Theta = W + H` using labeled and unlabeled training examples. The group penalties encourage **row sparsity in W** across tasks and **block sparsity in H** across task–view pairs. The sum can use every feature.

[2019 source](https://github.com/futuresun912/AGILE/tree/87ffc6dffd0828135e760351c944d6e5e1c1089d) · [Paper checks](docs/CLAIMS.md) · [Table 2 comparisons](docs/PAPER.md) · [Dataset coverage](docs/COVERAGE.md) · [CI](https://github.com/futuresun912/AGILE/actions/workflows/solver.yml)

## Quick start

Open the repository root in MATLAB or GNU Octave. These commands use synthetic data and require no compiled extension.

```matlab
setup_AGILE
test_AGILE           % solver, preprocessing and evaluation checks
test_prediction      % model selection and inference checks
demo_exp             % synthetic classification with held-out examples
demo                 % recover W and H, with plots in a desktop session
benchmark_AGILE      % fixed iteration timing
```

Run `setup_AGILE` once per session to use helpers, tests and benchmarks. The public model functions load their own dependencies. Use separate sessions for AGILE and SPLIT because their demos and some helpers share names.

## Fit the paper model

Each of `X`, `U` and `Xtest` is a task-by-view cell array of labeled, unlabeled and test data respectively. Use one row per example and align rows across views within a task. Keep each view's width fixed, using `zeros(0,d)` when a view has no unlabeled rows. Each `y{t}` holds one column of targets. Use −1/+1 for classification or real-valued targets with `flagRC=false` for regression.

```matlab
opts = struct('alpha',1,'beta',1,'gamma',1,'flagEta','line', ...
    'nIter',500,'absTol',1e-5,'flagRC',true);
[X,U,Xtest] = standardize(X,U,Xtest);
[theta,stats] = AGILE_train(X,U,y,opts);
[labels,scores] = AGILE_test(Xtest,theta,opts);
disp(stats.status)

% Exclude the appended bias from each view's group counts.
widths = cellfun('size',X(1,:),2);
s = agile_structure(stats.W,stats.H,widths,true);
disp([s.sharedActive,s.sharedTotal; s.outlierActive,s.outlierTotal])
```

Standardization uses both labeled and unlabeled training rows. [Group diagnostics](docs/CLAIMS.md#measuring-group-sparsity) explain how to read the active row and block counts. Check `stats.feasibility` and `stats.stationarity` if the solver hits the iteration limit.

## Predict on aligned binary tasks

Supply raw inputs as 1-by-view cell arrays for training (`L`), validation (`V`) and testing (`Xtest`). Use `U` for unlabeled training examples, with zero rows when unavailable. Use one row per example and one column per task in the −1/+1 label matrices `Y` and `Yv`. Keep the test set separate during selection.

```matlab
[model,report] = AGILE_fit(L,U,Y,V,Yv);
[labels,scores] = AGILE_predict(model,Xtest);
```

The default fit prefers checkpoints with active and zero groups in both factors. Inspect `model.structure` and `report.hasGroupPattern` for fallback. To require at least 20% zero groups separately in W and H, pass `struct('minZeroFraction',.20)` as a sixth argument. Infeasible requests raise an error.

See the [classifier grid](docs/PREDICTION.md) for `AGILE_select` and [warm starts and tuning](docs/TUNING.md) for `AGILE_tune`. Only the optional Optuna search needs Python during fitting.

## Limit the number of original features

A raw column limit is optional. A tight budget masks the predictor after fitting. This example caps the number of original columns at 30%, rounded down with a minimum of one. The [budget guide](docs/TUNING.md#original-feature-budgets) explains the selection criteria.

```matlab
opts = struct('maxFeatures',max(1,floor(0.30*sum(cellfun('size',L,2)))));
[model,report] = AGILE_sparse(L,U,Y,V,Yv,opts);
small = cellfun(@(x,j) x(:,j),Xtest,model.columns,'UniformOutput',false);
[labels,scores] = AGILE_predict(model,small,'selected');
disp(report.final(report.selected).active)
```

## Repository layout

| Location | Contents |
| --- | --- |
| Root | Solver, prediction and selection APIs, setup, demos and main test |
| [utils/](utils/) and [eval/](eval/) | Preprocessing, solver helpers and evaluation metrics |
| [tests/](tests/) | Regression tests and [test instructions](tests/README.md) |
| [benchmarks/](benchmarks/) | Runtime checks and [paired experiments](benchmarks/benchmark_paper.m) |
| [scripts/](scripts/) | Optional Optuna bridge and dataset preparation |
| [docs/](docs/) | [Benchmarks](docs/BENCHMARKS.md), usage guides and experimental protocols |

## Citation

If you use AGILE in your research, please cite the following paper.

```bibtex
@inproceedings{ijcai2019p485,
  author    = {Sun, Lu and Nguyen, Canh Hao and Mamitsuka, Hiroshi},
  title     = {Fast and Robust Multi-View Multi-Task Learning via Group Sparsity},
  booktitle = {Proceedings of the Twenty-Eighth International Joint Conference on Artificial Intelligence, {IJCAI-19}},
  editor    = {Kraus, Sarit},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  year      = {2019},
  pages     = {3499--3505},
  doi       = {10.24963/ijcai.2019/485},
  url       = {https://doi.org/10.24963/ijcai.2019/485}
}
```
