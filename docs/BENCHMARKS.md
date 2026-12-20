# AGILE benchmarks

[Quick start](../README.md) · [Classifier and parameter grid](PREDICTION.md)

## Solver and runtime

Run `setup_AGILE`, then `benchmark_AGILE` for the current code. For a paired comparison, extract [the original implementation](https://github.com/futuresun912/AGILE/tree/87ffc6dffd0828135e760351c944d6e5e1c1089d) into a separate directory and run the following from this checkout.

```matlab
setup_AGILE
benchmark_AGILE('/absolute/path/to/original/AGILE')
```

The two versions use the same synthetic split, training-only scaling and penalties. The benchmark warms up each solver, times three 60-iteration fits and reports their median. A separate run allows normal stopping. Hardware, BLAS and thread count affect timings.

The [earlier GitHub Actions run](https://github.com/futuresun912/AGILE/actions/runs/50503727233) measured a 2.64× MATLAB speedup for 60 iterations. This measurement covers a single fit. It excludes feature selection and validation search. With normal stopping, Octave accuracy on this synthetic example moved from 78.47% to 78.33% despite a lower objective. Objective reduction and predictive accuracy answer different questions.

### Numerical checks

The solver applies the operators by task and view, reuses their products and periodically recomputes them to limit roundoff. Backtracking includes the cross term in the joint update of W and H. Momentum restarts after an objective increase above roundoff unless `opts.restart=false`. These safeguards can change the iterates relative to 2019.

- `opts.flagEta='line'` selects backtracking. The starting step adapts to small operator norms. When `beta=0`, the unlabeled block drops out of the solver. Preprocessing may still use unlabeled features.
- For `'fix'`, supply a positive `opts.eta`. Set `opts.absTol=0` for a fixed iteration count.
- For positive tolerance, stopping requires an objective change at most `tol * max(1,previous objective)` and relative feasibility and stationarity at most `sqrt(tol)`. The stationarity scale accounts for small initial gradients.
- Each column of `stats.Fval` holds half the squared loss, the three weighted penalties in alpha, beta, gamma order and the full objective from Eq. (6). Inspect `status`, `iterations`, `eta`, `backtracks` and `restarts`. The fields `time` and `wallTime` report CPU and elapsed seconds.

The task-cell evaluation helpers now compute unsmoothed positive-class F1 and pool counts for micro F1. A task with no true or predicted positives contributes zero to macro F1. AUC omits single-class tasks. The real-data benchmark already used the separate matrix metrics.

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
setup_AGILE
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
overlap, so treat these comparisons as descriptive.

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

### Interpretation

These numbers describe the [previous prediction release](https://github.com/futuresun912/AGILE/tree/54a40909f1f28cabb880624547ccc55724fc7bb2). The tuned and transformed searches each fit six models but differ in feature mapping, centering and penalties. Their difference cannot be attributed to the optimizer alone. To compare the groups with equal fit counts, use `opts.mode='basic'` and `opts.mode='features'` on the same partitions.

On FOX, all five selected models in the independent replay assigned zero final weight to the image block. Using the text block alone with the same scaling reproduced every classification. The high score on this corpus gives little evidence for the benefit of combining views. Evaluate new feature choices on fresh data before drawing broader conclusions.

In the same independent replay, the six transformed candidates selected the same winners as all twelve on 45 of 45 dataset, seed and budget combinations. Restricting the grid removed 120,547 of 243,503 solver iterations. These counts exclude feature construction and depend on the data. Validate both modes before choosing the smaller search.

To separate the solver effect from the search, an independent NumPy check reran the same 12 candidates with the 2019 and updated optimization rules. At the 30% budget the newer rules improved held-out accuracy on four splits, tied on six and reduced it on ten. The change in mean accuracy was under 0.06 percentage points on each dataset. The strongest evidence for a prediction gain concerns the choice of features and parameters.
