# PACC · Polytree-Augmented Classifier Chains

A MATLAB implementation of [Lu Sun and Mineichi Kudo, IJCAI 2015, pp. 3834–3840](https://ijcai.org/proceedings/2015/539). PACC learns one conditional classifier per label. Each classifier observes the example and a small set of parent labels. Exact joint prediction on the resulting polytree can select a different label set from greedy classification or thresholded marginals.

**Start here** from this directory in MATLAB or GNU Octave. The demo and tests need no downloads, Java packages or optional toolboxes.

~~~matlab
model = demo_pacc();
addpath('tests')
test_pacc()
~~~

The full reference study ran on GNU Octave 9.4.0 with single-threaded OpenBLAS. The [CI workflow](.github/workflows/verify.yml) checks small examples on MATLAB and Octave. See the [benchmark results](docs/results.md) for split definitions, empirical results, input sensitivity and limits on the conclusions.

**Real-data result.** On 12 public datasets, the optional `enhanced` model exceeded both published metrics on every split plan (72/72 dataset-level comparisons). The default `paper` implementation met 16/24 references averaged across plans. [Grouped duplicate and proxy-feature checks](docs/results.md#what-the-comparisons-support) reveal sensitivity on Genbase and Flags.

**Reading the synthetic result.** On the literal Section 5.1 distribution the default learner achieved 0.21863 exact match and 0.57758 Macro-F1 across ten independently generated samples. The [independent probability calculation](docs/synthetic_bound.md) places the best possible population exact match near 0.218754. Table 1 reports a finite-sample score of 0.265. We preserve that reference and the printed generator. The cause of the gap is unknown.

## Fit and predict

Rows are examples. Use finite numeric features, including sparse binary inputs, and an N × L matrix of binary labels. Supply integer codes for nominal fields in X and give their one-based column indices in opts.categorical. Fit preprocessing on the training split by passing the original predictors to both calls.

~~~matlab
addpath('benchmarks')
[X,Y] = pacc_synthetic(1009,10000);
test = pacc_folds(Y,10,17,'shuffle') == 1;
opts = struct('maxParents',3,'lambda',1);
model = PACC_train(X(~test,:),Y(~test,:),opts);
[H,logJoint,marginals,audit] = PACC_predict(model,X(test,:));
[metrics,counts] = PACC_metrics(Y(test,:),H);
disp(metrics)                    % [exact match, positive-class Macro-F1]
disp(model.edges)                % one [parent child] pair per row
disp(model.node.diagnostics)     % optimization residuals and constant labels
~~~

Request only H for joint prediction without computing marginal probabilities. The third output gives unconstrained label probabilities. The fourth adds the greedy assignment, its joint score, the unconstrained MAP and a normalization check. Lower-level routines `pacc_infer` and `pacc_nonempty` accept user-supplied log-odds tables. Keep this directory on the path when loading a saved model. Use `addpath` on the chosen project only to avoid name collisions with PACC-LDF.

## Two configurations

- **paper** is the default. It follows the conference equations with explicit numerical choices for estimation, orientation and ties. Regular problems use conditional MI. Problems with more than 45 labels use marginal MI to match the five large tasks in Table 2. [Algorithm and options](docs/method.md)
- **enhanced** adds auxiliary feature evidence to the same fitted logistic conditionals, shifts class odds and, if every training row has a positive label, excludes empty decisions. These are extensions. They change what distribution or decision space is optimized. The same fitted model supports the conference prediction path.

~~~matlab
opts.mode = 'enhanced';
m = PACC_train(X(~test,:),Y(~test,:),opts);
h1 = PACC_predict(m,X(test,:),'paper');
h2 = PACC_predict(m,X(test,:),'enhanced');
~~~

For the Section 5.1 generator use the default mode. Its logistic conditional form is correctly specified. The real-data enhancements were developed for different feature and prevalence regimes. The benchmark fixes the mode per experiment, runs both configurations on every real split and never selects the better test score.

## Reproduction

The synthetic verification uses five independent primary samples and five separate sensitivity samples. The real benchmark uses 12 datasets, three split plans and 255 test folds. It includes matched BR, greedy decoding, the unconstrained enhanced decision and an auxiliary-only control on one full panel. Paper values enter only the final scoring audit. See [results and limitations](docs/results.md), [synthetic controls](docs/controls.md) and [the Bayes ceiling](docs/artificial.md).

1. Run `addpath('benchmarks')` and `run_study('input','synthetic_check','synthetic')` to regenerate the artificial data experiments and inference timings without any external data.
2. For real data follow [the download and verification guide](benchmarks/data/README.md). Real datasets are distributed by their original providers.
3. Run `run_study('input','study','all')` from the project root. Use a fresh output directory. For just the 12 real tasks use scope `'real'`. To inspect one task run `run_real('input','one_run','scene',17,'iterative')`. Each completed panel logs a CSV and a MAT file of out-of-fold predictions and graph edges. The full study also runs separate controls.
4. From the project root run the following commands. The audit independently rebuilds all 36 fold assignments and re-scores all five stored predictors. The release check validates the specific Octave reference study. It uses a proximity threshold of 0.001 for synthetic exact match and the average conditional probability gap. Scores from different MATLAB random streams may vary.

~~~sh
python3 benchmarks/synthetic_bound.py > study/synthetic_bound.json
python3 benchmarks/data/profile_inputs.py input study/input_profile.csv
python3 benchmarks/audit.py input study/real study/br.csv study/audited --strict-convergence
python3 benchmarks/check_archive.py study --strict-convergence
python3 benchmarks/verify_release.py study
~~~

The Python audit requires NumPy and SciPy. It never participates in estimation. The archive checker and release checker use only the Python standard library. Tests for corrupted results can be run with `python3 tests/test_audit.py` and `python3 tests/test_release.py`.

A matching random seed in MATLAB and Octave need not produce the same synthetic draws or inner holdouts. The outer Fisher–Yates permutation uses a specified 48-bit generator. The [split table](docs/panels.csv) records the unrounded metrics and average elapsed times per fold. An enhanced model can contain training centers and labels. Keep model files and raw datasets outside the public repository.

## Relation to PACC-LDF

The journal implementation [futuresun912/PACCLDF at ade484f](https://github.com/futuresun912/PACCLDF/tree/ade484fb5056e60be76c89b5149016e2acb2be7f) supplied the shuffle routine in `benchmarks/pacc_order.m` and informed the spanning-tree tie handling and optional kernel design. The conference learner uses the full predictors and the Section 4.3 joint decoder. Its independent MATLAB implementation does not require PACC-LDF or its label-specific feature selection. Historical Java code is unnecessary.

## Citation

~~~bibtex
@inproceedings{SunKudo2015PACC,
  author    = {Lu Sun and Mineichi Kudo},
  title     = {Polytree-Augmented Classifier Chains for Multi-Label Classification},
  booktitle = {Proceedings of the Twenty-Fourth International Joint Conference on Artificial Intelligence},
  series    = {IJCAI 2015},
  pages     = {3834--3840},
  year      = {2015},
  address   = {Buenos Aires, Argentina},
  url       = {https://ijcai.org/proceedings/2015/539}
}
~~~
