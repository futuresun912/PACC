# Benchmark results

**The enhanced model exceeds the 24 published real-data references in all three split plans.** The paper configuration meets 16 of 24 when averaged across plans. These configurations share a fitted polytree. The enhanced version adds kernel or neighborhood evidence, class offsets and a training-dependent nonempty decision rule. Its gains cannot be attributed solely to the polytree.

## Twelve real datasets

The IJCAI columns transcribe Tables 3 and 4. The other columns give the unweighted means of test-fold scores across three plans. Exact match (EM) requires all labels right. F1 is the mean of positive-class F1 over all labels, with zero for an empty denominator. Both scores use the same decisions. See [metric interpretation](artificial.md), [dataset means](summary.csv) and [individual plans](panels.csv).

| Dataset | IJCAI EM | Paper EM | Enhanced EM | IJCAI F1 | Paper F1 | Enhanced F1 |
|---|---:|---:|---:|---:|---:|---:|
| Scene | 0.510 | 0.54009 | 0.72386 | 0.610 | 0.68303 | 0.80711 |
| Emotions | 0.264 | 0.29121 | 0.32382 | 0.645 | 0.65952 | 0.69668 |
| Flags | 0.182 | 0.27623 | 0.21070 | 0.614 | 0.64468 | 0.69596 |
| Yeast | 0.165 | 0.17666 | 0.23016 | 0.395 | 0.37881 | 0.46439 |
| Birds | 0.424 | 0.49153 | 0.49877 | 0.256 | 0.32715 | 0.40818 |
| Genbase | 0.967 | 0.95631 | 0.98040 | 0.652 | 0.64067 | 0.69492 |
| Medical | 0.419 | 0.65654 | 0.68923 | 0.300 | 0.27177 | 0.39943 |
| Enron | 0.050 | 0.14473 | 0.12613 | 0.166 | 0.21303 | 0.26741 |
| LanguageLog | 0.162 | 0.21668 | 0.24933 | 0.059 | 0.03717 | 0.09462 |
| Mediamill | 0.137 | 0.11761 | 0.16004 | 0.210 | 0.09700 | 0.30267 |
| Bibtex | 0.020 | 0.16205 | 0.21312 | 0.123 | 0.25419 | 0.40824 |
| Corel5k | 0.003 | 0.00573 | 0.01140 | 0.037 | 0.02050 | 0.06655 |

- Two iterative splits (17, 41) and one shuffled split (73) give 10 folds on each of seven regular tasks and 3 folds on five large tasks. Across 255 folds, each method made 202,080 out-of-fold predictions, counting each example once per plan. The same rows recur across plans. Each comparison uses the unrounded fold mean for one dataset and one plan. The smallest enhanced margin was 0.007800 on Corel5k EM at seed 17. Individual folds vary.
- A separate Python audit verified the input digests, regenerated fold assignments, matched the prior study's split hashes, checked graph connectivity and re-scored all five stored prediction matrices. The maximum absolute difference was below 3 × 10⁻¹⁶. The largest absolute log normalizer was below 4.3 × 10⁻¹⁵. No greedy assignment had materially greater joint probability than MAP under the same fitted conditionals.
- The original software, seeds and exact files were unavailable. Development used seed 1 pilots on these same public datasets, including complete Flags, Birds and Genbase pilots and calibration work on Mediamill and LanguageLog. The three fixed panels carried over from an earlier implementation. They measure robustness to partition choice. They cannot establish performance on new populations.

## What the comparisons support

- Compared with independent logistic regressions (BR), the conference implementation improves mean EM on 12 tasks and Macro-F1 on 7. Against greedy prediction on the same graph it improves EM on 11 and Macro-F1 on 5. Exact MAP concerns the joint score under a fitted model. It does not optimize test Macro-F1.
- Enhanced PACC sacrifices some EM on Flags and Enron relative to this paper implementation. Removing all logistic and parent terms from the enhanced model on the complete first panel reduces EM on nine tasks and Macro-F1 on three. The auxiliary estimator contributes substantially. This study did not re-test the complete historical ranking of eight methods.
- Under additional grouped folds, enhanced Genbase EM and F1 fall to **0.93684 and 0.47971**, below both references. Groups are very uneven. The corresponding pooled scores averaged across plans are 0.94562 and 0.75094. Removing identical predictor and response columns using training rows only further reduces the fold means to 0.33743 and 0.35431. Grouped Enron and LanguageLog retain both historical targets. Removing the supplied colour count from Flags gives 0.14719 and 0.65422. These stress tests use different protocols from the main comparison. See [data notes](../benchmarks/data/README.md).

## Synthetic data

**Table 1 reports EM 0.265. The measured EM is 0.21863.** The difference is 0.04637. On ten independent 10,000-row samples, the default paper learner achieves Macro-F1 0.57758 versus 0.556. The known-distribution MAP rule gives 0.21864 EM on the same examples. The declared Section 5.1 generator has an optimal population EM in [0.218753607192, 0.218753722591] according to an independent [integer calculation](synthetic_bound.md) with [output](synthetic_bound.json). A finite sample may exceed its expectation. The original discrepancy remains unexplained.

The learner agrees with the known MAP assignment on 98.353% of these examples. Averaged over test inputs, the true conditional probability of success is 0.218643 for PACC and 0.218734 for known MAP, a shortfall of 0.0000911. The evaluation uses the known generator only for scoring. Both this gap and the observed distance from the population optimum fall within the chosen 0.001 tolerance, an engineering criterion without a significance interpretation.

The five primary and five follow-up samples at alpha 0.05 recover the correct skeleton on 100/100 folds and all directions on 88/100. In the primary 50 folds PACC scores 0.21746 EM versus 0.17148 for greedy inference on the same graph and 0.21740 for enumerated PCC. Only three more examples were correct than PCC. See [matched controls](controls.md) and [the generator](artificial.md).

## Numerical convergence and cost

In the real study all 10,425 nonconstant PACC fits and all 10,425 matched BR fits reached the relative gradient tolerance of 10⁻⁵. Another 153 constant responses use fixed logits per method. The 99,240 ordered pair tasks and their independent initial fits had zero unresolved models at tolerance 10⁻³. The previous internal version had 693 unresolved PACC, 625 BR and 5,216 ordered pair fits. These are stopping criteria for the fits, separate from the guarantee of exact inference.

Reusing the feature design and factorization, warm-starting conditional fits and updating only necessary blocks in exact neighbor search reduce repeated work. Summed elapsed times across the 255 folds for structure, nodes, auxiliary estimation and both prediction audits were 1,067.9 seconds versus 1,854.7 in the earlier implementation. The sum excludes BR, I/O and independent checks. Runs used GNU Octave 9.4.0 with one BLAS thread per worker on a shared Linux host. Parallel load differed between runs. This comparison cannot isolate a hardware-independent speedup or compare directly with the 2015 machine.

A second timing check ran one training and prediction call on fold 1 of iterative plan 17 in fresh processes. Four repetitions alternated the order of old and new code. Median elapsed seconds were 1.998 → 1.148 on Birds, 7.666 → 2.642 on Medical and 1.937 → 1.725 on Scene. These are illustrative timings on selected workloads. Neither the split nor any predictions were selected based on timing.

For a full rerun follow the [reproduction instructions](../README.md#reproduction). The separate validation archive contains saved predictions, directed edges, split hashes, hit counts, per-label confusion counts and controls. Its offline command is `python3 verify_release.py .`.
