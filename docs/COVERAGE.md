# AGILE on MIRFlickr and NUS-Scene

[Results for FOX and NUS-Object](PAPER.md) · [Paper](https://doi.org/10.24963/ijcai.2019/485) · [Supplement](https://www.bic.kyoto-u.ac.jp/pathway/canhhao/papers/AGILE_sup.pdf) · [Benchmark](../benchmarks/benchmark_paper.m)

Each entry gives **AUC / accuracy**. The reference is AGILE in Table 2. The selected column uses AGILE with the same validation procedure as the other two datasets. The control uses the same AGILE paths without a preference for group sparsity. Values are means over five grouped splits. SD is the sample standard deviation across splits. The last column shows mean exact zero fractions for rows of W and task–view blocks of H.

| Dataset | Labeled | Table 2 | Selected | SD | Control | Zeros in W / H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIRFlickr | 10% | 0.645 / 0.728 | 0.79481 / 0.81600 | 0.00371 / 0.00167 | 0.79481 / 0.81600 | 17.25% / 33.75% |
| MIRFlickr | 20% | 0.635 / 0.717 | 0.80975 / 0.82250 | 0.00369 / 0.00239 | 0.81001 / 0.82318 | 7.33% / 10.00% |
| MIRFlickr | 30% | 0.640 / 0.710 | 0.81234 / 0.82371 | 0.00354 / 0.00243 | 0.81412 / 0.82477 | 12.28% / 17.50% |
| NUS-Scene | 10% | 0.761 / 0.822 | 0.80632 / 0.86835 | 0.00249 / 0.00122 | 0.80632 / 0.86835 | 11.06% / 85.33% |
| NUS-Scene | 20% | 0.761 / 0.843 | 0.81993 / 0.87086 | 0.00232 / 0.00109 | 0.81993 / 0.87086 | 5.14% / 50.67% |
| NUS-Scene | 30% | 0.772 / 0.845 | 0.82583 / 0.87232 | 0.00203 / 0.00150 | 0.82583 / 0.87232 | 2.90% / 34.40% |

Both W and H had at least one zero group and one active group in 30 of 30 fits. All rows of Θ = W + H were active in 24 fits. The two penalties act on the separate factors. A dense sum is compatible with the model. In landmark models, support refers to mapped coordinates. It cannot be read as the number of original descriptors needed at inference.

## Evaluation

GNU Octave 9.4 used one BLAS thread and seeds 42521–42525. Each split orders groups of identical inputs by a random key. Labeled groups are the first 10%, 20% or 30%. AGILE gets an equally sized unlabeled fraction immediately after the labeled interval. The 60–80% interval supplies validation labels and the last 20% supplies test labels. Validation selects the model and decision threshold. No held-out test labels are used to rank candidates.

These are new splits of reconstructed datasets. Neither the original feature files nor the original split indices were available for an exact match. Dataset construction uses the full source population to define the tasks and eligible images before splitting. Different population definitions, feature transformations and validation budgets can affect the comparison with the published means. The splits overlap, so the differences do not establish statistical significance.

## MIRFlickr

Download [Toronto's flickr_data.tar.gz](https://www.cs.toronto.edu/~nitish/multimodal/flickr_data.tar.gz) from [Srivastava and Salakhutdinov](https://www.cs.toronto.edu/~nitish/multimodal/index.html). From the repository root, use Python 3.9 or later with NumPy and SciPy. The [converter](../scripts/prepare_mirflickr.py) reads just the required arrays and verifies their numeric digests. It also accepts an extracted directory containing `labels.npy` and `image/labelled`. Use a new output filename.

```sh
mkdir -p data
python3 scripts/prepare_mirflickr.py /path/to/flickr_data.tar.gz data/mir.mat
```

The two [MPEG-7 descriptors](https://www.cs.toronto.edu/~nitish/multimodal/data/README.txt) are the 150-dimensional edge histogram and the 43-dimensional homogeneous texture vector. The supplement describes 15 relevant labels. The public annotation files contain 14 explicit `_r1` flags. No separate `lake_r1` flag was available. Of 12,682 images with an explicit relevance flag, we retain tasks with at least 5% positives and images with at least one retained label. This yields 11,262 rows in 11,261 groups, eight tasks and 668–7,849 positives per task. The sample count, dimensions and class ranges match the paper. The 24 ordinary annotations used for other MIRFlickr experiments define a different task.

## NUS-Scene

Extract [NUS-WIDE-SCENE.rar](https://drive.google.com/file/d/19ZGAlwOWxXxW-mQQCBtr-haGtcp1KaUm/view) under `data/`. The [loader](../utils/load_nus_scene.m) gives the archive digest and checks the Train arrays in `ground truth` and `low level features`. Of 33 labels, 15 occur in at least 5% of 17,463 Train images. Filtering to images with at least one retained label leaves 16,404 rows. The official Test files are unused.

The supplied descriptors have 64, 225, 144, 73 and 128 columns. The paper lists 629 features in total. For the table above, we omitted the final coordinate of each view. **All five omitted coordinates vary.** The original omissions are unknown. Use `nus-scene-native` for the full 634 columns. The 629-column reconstruction and native mode keep the same rows and tasks.

At seed 42521 and 10% labeled, the AUC / accuracy pair was 0.80289 / 0.87002 with 629 columns and 0.80331 / 0.87047 with 634. This single sensitivity check is separate from the five-split table. All NUS-Scene training paths reached the iteration cap. Reported scores evaluate validation-selected checkpoints and do not imply convergence.

## Run the experiment

```matlab
setup_AGILE
mir = benchmark_paper('mirflickr','data');
scene = benchmark_paper('nus-scene','data/NUS-WIDE-SCENE');

% One native-width sensitivity check
native = benchmark_paper('nus-scene-native','data/NUS-WIDE-SCENE',42521,.1);
```

The optional second output contains fitted models and predictions. Request it for one seed and fraction at a time to limit memory. Random number generators can differ across MATLAB and Octave.
