# AGILE regression tests

Run `setup_AGILE`, then `test_AGILE` and `test_prediction` from the repository root in MATLAB or GNU Octave. No external data is required.

The solver checks cover the objective, fixed steps, sparse designs, empty unlabeled sets, small signals and zero trace penalty. Other checks cover training-only preprocessing, numeric types, held-out data and evaluation metrics.

The default suite also checks single and multiple starts, rank and dimension edge cases, checkpoint weights, stopping decisions, validation ties and inference with the selected model. `test_warm_proxy` compares the ridge results with a direct solve and checks approximate lasso on an orthogonal design.

To include the optional Python bridge, install [Optuna](../docs/TUNING.md) and run the following from the repository root.

```matlab
setup_AGILE
test_agile_tune(3)
```
