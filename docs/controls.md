# Synthetic controls and graph checks

Run from the repository root with a fresh CSV filename. The same data draws and shuffled folds are used in both calls. Save the optional graph matrix separately if desired.

~~~matlab
addpath('benchmarks')
seeds = [1009 2027 4093 8191 16381];
[rows,graph] = pacc_controls(seeds,'controls.csv');
pacc = run_artificial(seeds,'artificial.csv');
assert(isequal(rows(6:6:end,1:2),pacc(:,1:2)))
assert(isequal(rows(6:6:end,4:5),pacc(:,7:8)))
disp(sum(graph(:,3:8)==4,1))
~~~

Each sample seed generates 10,000 examples from Section 5.1. The fold generator uses a separate fixed seed of 17. Each fold has 9,000 training and 1,000 test examples. Standardization uses only training features. The logistic nodes use an unpenalized intercept and an L2 penalty of 1 on slopes for the summed negative log-likelihood, a maximum of 600 iterations and relative gradient tolerance of 1e-5. All controls use the same two evaluation functions as PACC. Ground truth never enters the first four predictors or the PACC estimator. Test responses are used only after prediction.

## Rows in controls.csv

Columns are sample seed, fold, method ID, exact set match and positive-class Macro-F1. The paper does not specify all randomization and optimization choices. These are matched reimplementations of the base methods.

| ID | Method | Fit and decision |
|---|---|---|
| 1 | BR | Independent logistic nodes, threshold 0.5 |
| 2 | CC | Each label uses every earlier label in a fixed shuffle, greedy prediction |
| 3 | PCC | Same fitted CC nodes, exhaustive joint MAP over all 32 assignments |
| 4 | BCC | Marginal-MI maximum spanning tree, one randomly chosen root, greedy prediction |
| 5 | Known graph | True parents supplied, coefficients refitted on each training fold, exhaustive joint MAP |
| 6 | Known distribution | Generator probabilities from the true logits, joint MAP by factor-tree inference |

The CC/PCC order is [1 3 5 4 2] from pacc_order(5,17). The BCC root is label 2 from the first position of pacc_order(5,18). Both are fixed before examining responses. Rows 5 and 6 are privileged diagnostics. They isolate graph estimation and coefficient estimation respectively. An oracle on finite samples may score below an estimated model. See [the population calculation](artificial.md).

## Reading the graph output

Columns 1 and 2 identify the sample seed and fold. Each subsequent pair gives the number of correctly recovered undirected edges and correctly recovered directed edges out of four.

- Columns 3 and 4 measure BCC with the fixed root and maximum indegree 1.
- Columns 5 and 6 use the same marginal MI estimator with the PACC orientation rule, maximum indegree 3 and significance level 0.05.
- Columns 7 and 8 repeat the preceding graph diagnostic at 0.01. This sensitivity check leaves all predictions unchanged.

Compare the latter counts against columns 10 and 9, respectively, of run_artificial output for conditional-MI PACC. A tree can recover every undirected edge yet miss the true collider. A single-parent BCC cannot represent the two incoming edges of label 3 simultaneously. Same-sample MI and conditional MI may obtain the same skeleton here. The synthetic design alone cannot establish that one skeleton estimator is generally superior.

## Resolving conflicts between candidate colliders

The maximum spanning tree uses deterministic dense Prim traversal following the [PACC-LDF implementation](https://github.com/futuresun912/PACCLDF/blob/ade484fb5056e60be76c89b5149016e2acb2be7f/private/pacc_tree.m). For Eq. (10), the marginal binary independence test uses the likelihood ratio statistic 2 n I with its asymptotic chi-squared reference law on one degree of freedom. Failure to reject is only a heuristic for independence. Small contingency counts, weak signal and repeated tests can make it unreliable. The paper leaves the significance level and conflict resolution unspecified.

Every incoming pair must pass this check. Only variable labels with positive incident evidence can form a collider. For compatible pairs the score is the weaker incident weight times the marginal test p-value. A dynamic program on the undirected tree maximizes the sum of scores subject to the parent cap. For each vertex there are two states, according to the direction of its edge toward the previous tree vertex. Given the incoming set, the remaining neighbor subtrees are independent optimization problems. A reverse traversal computes their scores and a forward traversal decodes the directions. Equal scores prefer leaving the current Prim direction unchanged when this is among the maximizers.

All singletons, pairs and triples are searched. For sets of four or more parents only, when over 16 neighbors can participate, retain up to 16 promising neighbors using subtree score changes and incident pair scores, with priority for the previous tree vertex. Inspect model.graph.truncated and model.graph.exact. This limit never applies at the default cap of 3. Exact optimization here concerns the stated orientation score for a fixed skeleton. It gives no guarantee of causal identifiability. Inference on the resulting polytree has a separate exact MAP guarantee.
