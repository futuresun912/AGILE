# AGILE prediction and group sparsity

See [MIRFlickr and NUS-Scene](COVERAGE.md) for the other two datasets, source checks and assumptions.

[Paper, Table 2](https://doi.org/10.24963/ijcai.2019/485) · [Objective and checks](CLAIMS.md) · [Data sources](BENCHMARKS.md#data-and-reproduction) · [Run the experiment](#reproduce)

## Prediction

Each cell gives **AUC / accuracy**. Selected values are unweighted means over five held-out splits. SD is the sample standard deviation across those splits. The last column removes the preference for group sparsity from validation, keeping all four fits and their checkpoints unchanged.

| Dataset | Labeled | Table 2 | Selected | SD | Without preference |
| --- | ---: | ---: | ---: | ---: | ---: |
| FOX | 10% | 0.985 / 0.956 | 0.99337 / 0.96929 | 0.00122 / 0.00926 | 0.99335 / 0.96897 |
| FOX | 20% | 0.988 / 0.963 | 0.99576 / 0.97730 | 0.00147 / 0.00514 | 0.99576 / 0.97730 |
| FOX | 30% | 0.991 / 0.969 | 0.99679 / 0.98014 | 0.00050 / 0.00378 | 0.99679 / 0.98014 |
| NUS-Object | 10% | 0.884 / 0.888 | 0.88984 / 0.89543 | 0.00366 / 0.00192 | 0.89027 / 0.89522 |
| NUS-Object | 20% | 0.871 / 0.889 | 0.90013 / 0.89961 | 0.00501 / 0.00259 | 0.90038 / 0.90105 |
| NUS-Object | 30% | 0.874 / 0.890 | 0.90426 / 0.90079 | 0.00375 / 0.00215 | 0.90590 / 0.90269 |

Both selected means exceed the printed values in all six settings. These are comparisons to historical point estimates on two of the four datasets. The grouped splits, validation labels, feature maps, initialization, stopping and calibration can all affect the comparison. The results do not isolate solver improvements or establish statistical superiority. The same corpora were used in earlier engineering studies.

## Which groups vanish?

Eq. (6) penalizes the rows of W and the task–view blocks of H. The predictor uses **Θ = W + H** directly. Each percentage is the mean fraction of groups with all entries exactly zero. The Θ column is descriptive. All five NUS-Object models at 30% had an active coefficient in every row of Θ.

The last two columns give a secondary sensitivity analysis. Require at least 20% zeros separately in W and H when selecting among the same validation checkpoints, with at least one active group in each. All 30 splits had an eligible checkpoint. This cutoff is an optional deployment choice introduced after inspecting supports. It is absent from the paper.

| Dataset | Labeled | Zero W / H | Zero Θ rows | Zero W / H with 20% minimum | AUC / accuracy with minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| FOX | 10% | 97.6% / 50.0% | 25.3% | 97.6% / 50.0% | 0.99337 / 0.96929 |
| FOX | 20% | 94.7% / 50.0% | 21.9% | 94.7% / 50.0% | 0.99576 / 0.97730 |
| FOX | 30% | 96.7% / 50.0% | 21.6% | 96.7% / 50.0% | 0.99679 / 0.98014 |
| NUS-Object | 10% | 18.4% / 37.1% | 7.3% | 31.8% / 85.7% | 0.89006 / 0.89533 |
| NUS-Object | 20% | 7.7% / 16.6% | 0.8% | 27.4% / 93.1% | 0.89741 / 0.89737 |
| NUS-Object | 30% | 4.9% / 4.0% | 0.0% | 33.4% / 82.9% | 0.89801 / 0.89665 |

FOX selected the signed square-root representation in all 15 cases. The image block of Θ was zero each time, so these scores provide little evidence of a gain from combining views. NUS-Object selected the 640-landmark path throughout. Its W rows refer to landmark coordinates. Removing a landmark coefficient does not imply an original input can be dropped. See [original feature budgets](../README.md#limit-the-number-of-original-features).

## Selection and evaluation

- Group identical FOX image descriptors and identical NUS-Object inputs. Use 1,523 FOX articles with the corpus-wide descriptor filter and 10,370 official NUS-Object Train images with at least one retained label. This evaluation holds out part of that filtered population. No official Test images enter this table.
- Use the same group permutation across tasks and views. At labeled fraction p take the first p of groups for supervised training and the next p for unlabeled consistency. Round cumulative boundaries down. Reserve groups from 60% to 80% for labeled validation and the last 20% for testing. Leave the intervening gap unused. Training fractions exclude the additional validation labels.
- [AGILE_fit](../AGILE_fit.m) evaluates four paths. One uses signed square roots with training-based view weights. The others use Gaussian features with up to 320, 320 and 640 labeled landmarks per view. Only the last two use ridge initialization. The three regularizers scale with training gradients and unlabeled sample count. The [solver](../AGILE_train.m) shares matrix products across tasks with identical inputs.
- Consider steps 10, 20, 40, 60, 80, 120 and the last step, with a cap of 160 per path. A shared validation rule calibrates accuracy thresholds. Rank by validation AUC plus accuracy, keeping the first exact tie. AUC averages tasks with both classes and uses half credit for tied scores. Accuracy averages binary decisions. When all tasks have a single validation class, rank by accuracy alone.
- By default prefer checkpoints with at least one active and one zero group in **each** factor. If none qualify, the best unrestricted fit is returned and `report.hasGroupPattern` is false. Setting `minZeroFraction` makes the request mandatory and raises `AGILE:GroupTarget` when infeasible. No post-fit mask or refit is used.
- The search averaged 628.3 solver steps in total. The retained step averaged 61.3. Search cost includes the other fits and preprocessing. Terminal solver diagnostics in `report.fits` do not certify convergence at earlier checkpoints.

## Reproduce

From the repository root with the [local datasets](BENCHMARKS.md#data-and-reproduction), run

```matlab
setup_AGILE
f = benchmark_paper('fox','data/FOX');
o = benchmark_paper('object','data/NUS-WIDE-OBJECT');
for r = {f,o}
    a = r{1};
    for p = [.1 .2 .3]
        b = a([a.fraction]==p);
        fprintf('%.0f%%  %.5f  %.5f\n',100*p,mean([b.auc]),mean([b.acc]))
    end
end
```

The tables use GNU Octave 9.4, single-threaded BLAS and seeds 42521 through 42525. MATLAB may generate different permutations with the same seeds. Request the second output for split indices, factors, validation records and scores, preferably one seed and fraction at a time to limit memory. For the sensitivity check pass `struct('minZeroFraction',.20)` as the sixth argument of AGILE_fit inside the benchmark. The published check replayed only changed paths after selecting eligible checkpoints from the stored validation records.
