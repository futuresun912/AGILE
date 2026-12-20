# AGILE paper and implementation checks

[IJCAI 2019 paper](https://doi.org/10.24963/ijcai.2019/485) · [Supplement](https://www.bic.kyoto-u.ac.jp/pathway/canhhao/papers/AGILE_sup.pdf) · [Benchmarks](BENCHMARKS.md) · [Tuning](TUNING.md)

The paper studies a linear predictor with a structured decomposition. To inspect the decomposition, use [AGILE_train](../AGILE_train.m) and retain its second output. Validation, warm starts, nonlinear input maps and hard feature limits are separate engineering choices.

## What the code checks

| Paper claim | Implementation and evidence | Scope |
| --- | --- | --- |
| Linear prediction, Eqs. (1)–(2) | [AGILE_test](../AGILE_test.m) averages the view scores of each task using Θ = W + H. [Solver tests](../tests/test_agile_solver.m) check direct products, unequal task sizes and sparse inputs. | The paper assumes centered inputs and targets. The optional standardizer adds a bias per view. |
| Common features and task–view outliers, Eqs. (4)–(6) | [Row shrinkage](../utils/prox_L21.m) acts on W across tasks. [Block shrinkage](../utils/prox_LG1.m) acts on each view within each task of H. The exact checks below recover two shared rows and one exceptional block. | These penalties encourage group sparsity in W and H. No sparsity requirement applies to their sum. |
| Flexible consistency, Eqs. (7)–(9) | Each task contributes the nuclear norm of its matrix of unlabeled view predictions from W. The code applies [singular value thresholding](../utils/prox_T.m) per task. The exact checks compare aligned and orthogonal predictions, then remove the penalty. | The lower bound uses the Frobenius norm of the separate prediction columns, as in supplementary Eq. (5). Summing columns first changes the bound. Low rank permits variation in scale and sign. |
| Optimization, Eqs. (10)–(15) | With Z denoting the view prediction matrix, the solver thresholds Z + Q at β to obtain P and adds Z − P to Q, as in Eq. (10). The line search includes the joint change in W + H. | Eq. (6) is convex. The six exact checks establish agreement with known optima for those inputs. They do not prove a convergence rate for restarted, finite-budget or validation-selected paths. |
| Linear dependence on features and labeled rows, §4.1 and Fig. 4 | With total width d, task sizes n and m, and V views, each dense operator pass costs O(d(n + m)) per task. An m × V thin SVD costs O(m V min(m,V)). No global block matrix is needed. | This describes single passes with fixed remaining dimensions. Backtracking can repeat products. [Timing](../benchmarks/benchmark_AGILE.m) compares two implementations at fixed work. Feature maps, warm starts and candidate search add separate costs. |

## Measuring group sparsity

For view index sets $I_v$, the two group penalties in Eq. (6) are

$$
\alpha\sum_j \lVert W_{j,:}\rVert_2
+ \gamma\sum_{t,v}\lVert H_{I_v,t}\rVert_2.
$$

One W group spans all tasks for a single feature. One H group spans all features of one view for a single task. A single active H block can therefore use every feature in that view, including rows where W is zero. The prediction matrix Θ = W + H can have full row support even with many zero groups in both components. Conversely, cancellation in the sum can conceal two active groups. [The tests](../test_AGILE.m) cover both cases.

[agile_structure](../utils/agile_structure.m) reports exact nonzero group counts and Euclidean group norms. Use `sharedRowNorm` to rank W rows and `outlierBlockNorm(v,t)` to inspect the H block for view v and task t. The scalar fields `sharedNorm` and `outlierNorm` give the Frobenius norms of the two components. Look at both magnitudes and counts. An all-zero component makes no contribution, and a tiny nonzero group counts as active. No particular fraction of groups must vanish for every choice of penalties or stopping iteration.

Pass the model's actual view widths in training order. When a trailing bias is present in each view, pass `true` to omit those rows from the report. The optimizer still applies the penalties to the full matrices. Pass `false` to include all rows. With a landmark map, W indexes the mapped coordinates. Raw input acquisition cost is a [separate question](TUNING.md#original-feature-budgets).

For example, the FOX reference fit at seed 941 in the [paired evaluation](TUNING.md#paired-evaluation) reached the 500-step cap with **38 of 3,458 W rows** and **4 of 8 H blocks** active. Their sum used 2,747 rows. The large support of the sum is compatible with sparsity in both components.

## Known optima and simulated support

Run from the repository root. No external datasets or toolboxes are required.

```matlab
setup_AGILE
test_AGILE                         % Includes six exact-solution checks
test_prediction
r = check_AGILE_claims(0:4);        % Also run the five seeded recovery trials
```

[check_AGILE_claims](../benchmarks/check_AGILE_claims.m) uses an orthonormal labeled design with four tasks and three views. Two signal columns of equal length w contribute √2 w to the trace norm when aligned and 2w when orthogonal. Each geometry is solved from zero and a dense start, with an additional pair at β = 0. The checks require convergence, matching support and a recomputed objective within 1e−8 of a feasible dual lower bound.

The optional experiment follows the [designed demo](../demo.m) with α = 10, β = 1 and γ = 36. It excludes bias rows. On GNU Octave 9.4 with one BLAS thread and seeds 0–4, the mean precision of the 93 largest W row norms was **0.9183**. Counting every exact nonzero row as selected gave support F1 **0.4905**. The mean H block F1 was **0.8580**. All five fits reached the 500-step cap. The true and fitted Θ each used all 300 rows, consistent with the structured decomposition. This measures ranking and support on one design. It does not reproduce the full outlier sweep against three competing methods in Fig. 3.

## Real inputs

**Regularizer ablation.** This paired check uses the [filtered NUS-Object Train data](BENCHMARKS.md#data-and-reproduction), seven tasks and 634 descriptors. GNU Octave 9.4 used seeds 801–804 with the group ordering of [benchmark_prediction](../benchmarks/benchmark_prediction.m), 30% labeled, 30% unlabeled, 20% unused and 20% held out. Scaling and per-view biases use only the two training portions. Fits start at zero and use line search with a 500-step cap and tolerance 1e−5. All four settings use the same folds, uncentered ±1 targets and zero decision threshold. Each entry averages four splits. Counts exclude bias coordinates.

| (α, β, γ) | AUC | Accuracy | Active W rows | Active H blocks | Active Θ rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| (1, 1, 10) | 0.88902 | 0.89375 | 633.50 | 35.00 | 634.00 |
| (0, 1, 10) | 0.88928 | 0.89422 | 634.00 | 35.00 | 634.00 |
| (1, 0, 10) | 0.88454 | 0.89444 | 622.25 | 0.50 | 622.75 |
| (1, 1, 0) | 0.88687 | 0.89346 | 615.50 | 35.00 | 634.00 |

The full setting improved AUC over β = 0 in every split, with slightly lower accuracy. Unlabeled inputs still influence scaling at β = 0. The full setting also improved mean AUC over γ = 0, while α = 0 had marginally better mean AUC and accuracy. Every full fit used all 35 H blocks and nearly all W rows. These particular parameters and iteration cap produced little group sparsity on this dataset.

All 16 fits hit the step cap. Mean stationarity and feasibility residuals for the full setting were 0.898 and 0.046, above the stopping threshold of 0.00316. These scores reflect both regularization and optimization progress. Four overlapping splits at fixed parameter values cannot establish the ranking in Fig. 5 or a universal benefit for each term.

<details>
<summary>Reproduce the NUS-Object comparison in MATLAB or Octave</summary>

Run from the repository root after setting `folder` to the NUS-Object directory. Each line prints seed, penalties, AUC, accuracy, the three counts and solver status. MATLAB and Octave can seed the generator differently.

```matlab
setup_AGILE
[X,Y,g] = agile_dataset('object',folder);
assert(max(g) == 10370 && size(Y,2) == 7)
T = size(Y,2);
for seed = 801:804
    rng(seed,'twister')
    [~,i] = sort(rand(max(g),1));
    pos = zeros(size(i)); pos(i) = (1:numel(i)).';
    [r,idx] = sort(pos(g));
    rows = @(id) cellfun(@(z) z(id,:),X,'UniformOutput',false);
    l = idx(r<=3111); u = idx(r>3111 & r<=6222); t = idx(r>8296);
    [L,U,D] = standardize(rows(l),rows(u),rows(t));
    d = cellfun('size',D,2);
    for reg = [1 1 10; 0 1 10; 1 0 10; 1 1 0].'
        o = struct('alpha',reg(1),'beta',reg(2),'gamma',reg(3), ...
            'flagEta','line','nIter',500,'absTol',1e-5);
        [theta,s] = AGILE_train(repmat(L,T,1),repmat(U,T,1),num2cell(Y(l,:),1).',o);
        [auc,acc] = agile_metrics(Y(t,:),([D{:}]/numel(D))*theta);
        groups = agile_structure(s.W,s.H,d,true);
        counts = [groups.sharedActive,groups.outlierActive,groups.thetaActive];
        fprintf('%d  %d %d %d  %.6f  %.6f  %d %d %d  %s\n',seed,reg,auc,acc,counts,s.status)
    end
end
```

</details>

**Comparisons with other methods.** Table 2, Figs. 3–6 and the supplemental significance tests concern their original splits, competing methods and parameter searches. The repository reports new comparisons on [FOX and NUS-Object](PAPER.md) and [MIRFlickr and NUS-Scene](COVERAGE.md). The original partitions, sensitivity grid and statistical ranking remain unverified.

## Optional limits on original features

Count an input as removable when its entire Θ row is zero and no other input transform depends on that column. Keep intercepts separate. Row normalization and Gaussian landmark maps can still use a raw feature even when a mapped weight is zero. On the grouped FOX comparison in [Benchmarks](BENCHMARKS.md), removing a whole image view left the selected models' classifications unchanged. That experiment alone cannot establish a gain from using both views.

[AGILE_sparse](../AGILE_sparse.m) uses per-column scaling. By default it compares the candidate's active W rows, active H blocks and active Θ rows against the terminal cold fit before any masking. It then limits deployed columns by Θ row norm and checks validation accuracy and AUC (when defined) against the reference under the same budget. This controls counts, without guaranteeing the same feature identities or held-out scores. Masking changes the fitted predictor and lies outside Eq. (6).
