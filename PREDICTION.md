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
single-class tasks. The positive-class F1 scores have no pseudocounts, unlike
the legacy demo. An empty F1 denominator contributes zero.

## Data and reproduction

Use a local folder for each dataset. No datasets are included.

- [FOX news, Qian and Zhai (CIKM 2014)](https://sites.google.com/site/qianmingjie/home/datasets/cnn-and-fox-news).
  Extract FOX_ImageFeatureNormalizedMat.mat, FOX_TFIDF_Normalized.mat and
  FOX_LabelMat.mat from FOX.zip. As in the
  [AGILE supplement](https://www.bic.kyoto-u.ac.jp/pathway/canhhao/papers/AGILE_sup.pdf),
  descriptor selection is corpus-wide. Keep 747 varying image features
  and 2,711 words present in at least 1% of articles. All 1,523 articles
  stay in the dataset. Group identical image descriptors together
  (1,381 groups, including 106 repeated images).
- [NUS-WIDE-OBJECT, Chua et al. (CIVR 2009), public mirror](https://drive.google.com/drive/folders/1WDunEa59MOiKXcbDKNDwoD0sOSB6bAPe).
  Preserve the subdirectories `ground truth` and `low level features`.
  The views are CH, CM55, CORR, EDH and WT. Keep birds, boats, flowers,
  rocks, sun, tree and vehicle. These have at least 5% positives among
  the 17,928 official Train rows. The object benchmark retains the 10,370
  rows with any retained label. The separate object-all experiment includes
  all Train rows. With the fifth argument true, both score all nonoverlapping
  official Test rows and also report the subset with any retained label.
- [Emotions and Yeast MATLAB files](https://github.com/futuresun912/MLC_Matlab/tree/23b28c2d93fed9125a1b094b3b4b9cbf27f15795/data).
  Put emotions.mat and yeast.mat in a folder. View widths are 64 and 8
  for Emotions, 79 and 24 for Yeast. These are additional multi-label benchmarks.

```matlab
test_prediction
e = benchmark_prediction('emotions','data',101:105);
y = benchmark_prediction('yeast','data',101:105);
f = benchmark_prediction('fox','data/FOX',101:105);
f10 = benchmark_prediction('fox','data/FOX',101:105,500,false,0.1);
f20 = benchmark_prediction('fox','data/FOX',101:105,500,false,0.2);
o = benchmark_prediction('object','data/NUS-WIDE-OBJECT',101:105,500,true);
oa = benchmark_prediction('object-all','data/NUS-WIDE-OBJECT',101:105,500,true);
```

Each seed orders groups by sorted random keys from MATLAB's twister.
Octave can initialize its generator differently. The first 30% of groups
are labeled, the next 30% unlabeled, then 20% validation and 20% held out.
For smaller budgets unused training groups are skipped. Groups are shared
across tasks. The benchmark returns split indices, per-candidate diagnostics,
selected IDs and scores indexed by seed, method and metric. The original
paper used different draws and tuning. Use paired comparisons within
this protocol. The 500-iteration cap can bind, so check the status and
residuals before interpreting any fitted decomposition.

Running **AGILE solver checks** manually in GitHub Actions fetches
checksum-verified Emotions and Yeast files, and tries FOX when available.
Regular pull request checks run only the synthetic tests and timing benchmark.

## Paired benchmark notes

The following exploratory results are means over seeds 101–105 at the 30%
budget above, using an independent double-precision NumPy/SciPy implementation
of the same updates. Each entry is **mean AUC / per-label accuracy**.
All variants within a row use the same labeled, unlabeled, validation and
test indices. The regularization grid and feature options were developed
on other validation splits of these same corpora. The repeated splits can
overlap, so these are descriptive comparisons, not significance tests.

| Dataset | Default | Tuned, 6 fits | Transformed, 6 fits | Full, 12 fits |
| --- | --- | --- | --- | --- |
| FOX | .9582 / .9070 | .9794 / .9445 | .9978 / .9813 | .9978 / .9813 |
| NUS-Object | .8893 / .8941 | .8983 / .8978 | .9062 / .9019 | .9062 / .9019 |
| Emotions | .7783 / .7482 | .8165 / .7740 | .8347 / .7888 | .8347 / .7888 |
| Yeast | .6489 / .7840 | .6779 / .7958 | .6885 / .8043 | .6885 / .8043 |

The transformed and full searches picked the same models in these runs.
FOX chose ID 8 in every split, and NUS-Object chose ID 12. The latter
uses nonlinear features. The full winner reached the convergence checks
on the five FOX splits and the iteration cap on the other 15 splits.
This measures prediction at a fixed budget. Default and tuned refer to
this benchmark's controls, not to the results in Table 2 of the paper.

Thresholds are sensitive to class proportions. For example, when the
filtered NUS-Object models scored **all 12,072 official Test images**,
including images with none of the seven labels, default, fullZero and
full gave .8604 / .9177, .8801 / .9270 and .8801 / .9129, respectively.
Their macro F1 values were .4143, .4475 and .4917. These are five
predictors evaluated on one fixed test set. On the internal Yeast splits,
macro F1 dropped from .3652 to .3618 with accuracy calibration.
Choose the operating point on validation data representative of deployment.
