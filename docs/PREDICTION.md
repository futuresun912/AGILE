# Prediction with AGILE

The optional classifier supports **aligned** views and binary tasks. Each
row describes one example across all views and tasks. Use the original
`AGILE_train` and `AGILE_test` for task-specific matrices or regression.
The new path calls the same solver for every candidate, with the same
squared loss, three penalties, parameter decomposition and view averaging.
Feature maps and thresholds are additional engineering choices.

## Using your own data

From the repository root, place one matrix per view in each 1-by-V cell
array. Use samples as rows and preserve view order. Y and Yv have one
column per task and entries in {-1,+1}. Provide shuffled labeled examples
in Xl and Y, aligned unlabeled examples in U, and validation examples in
Xv and Yv. Use zeros(0,d) in each U cell for an empty unlabeled set.

```matlab
addpath('utils')
opts = struct('mode','full','nIter',500,'absTol',1e-5);
[model,report,controls] = AGILE_select(Xl,U,Y,Xv,Yv,opts);
[prediction,scores] = AGILE_predict(model,Xtest);
[auc,accuracy,detail] = agile_metrics(Ytest,scores,model.threshold);
disp(report([report.index] == model.index))
save('fitted_agile.mat','model')
```

Keep the test set separate until after selection. Save the whole model,
including scaling, any landmarks, the target offset and thresholds. Future
predictions need only the original views. A single call to AGILE_predict
uses one fitted predictor. Fitting all candidates takes more time than
fitting the default once.

## Selection and controls

The selector maximizes the sum of mean validation AUC and mean validation
binary accuracy. Ties go to the earlier row. If no task has both classes
on validation, accuracy alone determines selection. No refit uses validation
labels as extra training examples.

| opts.mode | Candidate IDs | Purpose |
| --- | --- | --- |
| basic | 1–6 | Standardized features and a bias column per view |
| linear | 1–8 | Also allow row normalization and signed square roots, without RBF landmarks |
| features | 7–12 | Six transformed candidates for a fit-count matched comparison with basic |
| full | 1–12 | Search both sets, the default mode |

IDs 1–3 use absolute (alpha,beta,gamma) triples (1,1,1), (10,1,10)
and (1,0.1,100). The remaining triples in AGILE_select.m are relative.
For centered labeled targets Yc and each transformed labeled view Xv,
compute Gv = Xv' * Yc / V. Let A be the maximum row norm of all Gv
and C the maximum column norm over individual Gv. A relative triple
(a,b,c) sets alpha = a A, gamma = c C and beta = b gamma / sqrt(max(1,M))
for M unlabeled rows. These are search heuristics.

- ID 7 standardizes each view and normalizes each example to norm 10.
- ID 8 applies a signed square root followed by the same normalization.
  Each view is scaled by the off-diagonal alignment of its Gram matrix with
  the centered training label Gram matrix, relative to the strongest view.
  The scale is at least 0.1. If all alignments are nonpositive the views have equal scale.
- IDs 9–12 use Gaussian similarities to the first min(320,L) shuffled
  labeled examples in each standardized view. The exponent uses squared
  distances divided by the median labeled-to-landmark squared distance.
  The rates are 2, 4, 3 and 3. The last two also normalize the standardized
  rows to unit length before measuring distances. Similarities are standardized.

All fitted standardizations use labeled plus unlabeled training features.
A zero training range maps to zero in standardized representations. IDs
7–12 center transformed features on labeled rows and center training targets,
then restore the labeled target means when scoring.

A shared rule supplies task-specific cuts. The 15 choices include zero,
signed multiples of validation score standard deviations (0.25, 0.5, 0.75,
1) and multiples of the labeled target means (0.2, 0.35, 0.5, 0.65, 0.8, 1).
The first choice maximizing validation accuracy wins. To keep the same
selected predictor and adjust its operating point, set
`opts.calibration = 'none'` for a zero cut or `'macroF1'` to maximize
validation macro F1 over those choices. The selection report and comparison
controls retain their original thresholds. Thresholds do not affect AUC.

In full mode controls.default uses ID 1 and a zero cut. controls.tunedZero
selects among 1–6 with cuts fixed to zero. controls.tuned, controls.linear
and controls.features use their respective candidate ranges with calibration.
The benchmark also evaluates the full winner with cuts reset to zero
(fullZero). Accuracy averages binary decisions, exact match requires all
labels in the row to be correct. AUC gives half credit for ties and excludes
single-class tasks. The positive-class F1 scores have no pseudocounts. An empty F1 denominator contributes zero.

See [BENCHMARKS.md](BENCHMARKS.md) for data sources, commands, solver diagnostics and paired results.
