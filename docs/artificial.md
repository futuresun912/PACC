# Artificial data and the population benchmark

[Section 5.1 of the paper](https://ijcai.org/proceedings/2015/539) specifies two uniform features on the square $[-0.5,0.5]^2$ and five binary labels. The generator draws the first two labels independently given the features. It draws the remaining labels from the conditional distributions in the order $3,4,5$. The graph is $1 \to 3 \leftarrow 2$, followed by $3 \to 4 \to 5$. The known graph is reserved for auditing and oracle comparisons. Training estimates the graph from training data.

From the project root, run the following with a new output filename.

~~~matlab
addpath('benchmarks')
q = pacc_bayes(512,'bayes.csv')
~~~

## What accuracy can the stated model achieve?

At each feature vector $x$, an exact match requires all five labels to be correct. For a fresh independent observation, the best possible conditional success probability is $g(x)=\max_y P_x(y)$. The maximizer is a joint MAP assignment. The population ceiling for expected exact match is the integral of $g$ over this unit-area square. The calculation enumerates all 32 assignments directly from the printed logits, without fitting any coefficients.

A 512 × 512 midpoint grid gives **0.218754** for expected exact match and **0.577180** for the same MAP decision's population Macro-F1. Each predicted assignment contributes its conditional expected true positives, predicted positives and actual positives to the latter calculation. The ratios are formed after integration. MAP need not maximize Macro-F1.

For fixed $y$, each logistic factor is between zero and one. Its absolute derivative in coordinate $i$ is bounded by $|b_{ij}|/4$, with $b_{ij}$ the coefficient of feature $i$ in logit $j$. The product rule gives coordinate Lipschitz bounds $6/4$ and $5/4$ for each assignment probability. Taking the maximum preserves both bounds. In each cell of an $m$ × $m$ midpoint grid the mean absolute deviation of either coordinate from its center is $1/(4m)$. Hence the midpoint approximation $A_m$ satisfies

$$
\left|A_m - \mathbb E_X[g(X)]\right| \le \frac{11}{16m}.
$$

At $m=512$, the quadrature bound is 0.001343. The resulting upper endpoint is **0.220097** rounded upward. This bound covers numerical integration of expected exact match in real arithmetic. Floating-point rounding, Macro-F1 and finite-sample variation are outside its scope. As a check, 513 off-grid points from the generator are evaluated by full enumeration and by the factor-forest solver. The routine checks the joint probabilities, MAP labels via their probabilities, marginal probabilities and normalization to a tolerance of $10^{-12}$.

## Independent verification

An [integer calculation](synthetic_bound.md) separately evaluates a finer grid with outward rounding, using convexity bounds and max-product elimination. It brackets the optimal population EM between 0.218753607192 and 0.218753722591. The first method is a direct enumeration check. Its estimate need not fall inside the second method's much tighter bounds, since it also has a quadrature error.

For the test features, the empirical measure of conditional regret is the mean of the probability difference between the true MAP assignment and the learner’s assignment. Evaluate both assignments under the same printed distribution. This diagnostic is independent of the realized test responses at scoring time. It uses known generator parameters only after predicting. Both the observed exact-match distance from the certified optimum and the conditional regret must be at most 0.001 for the release check. These are engineering acceptance tolerances used to interpret proximity to the optimum. They are not significance tests.

## Reading Table 1

Table 1 reports 0.265 exact match and 0.556 Macro-F1 for PACC. The first number exceeds the population ceiling under the printed distribution. An observed score on a finite sample can exceed its expectation. The ceiling alone cannot establish what happened on the original sample or explain the difference. Keep the equations, feature range and evaluation protocol fixed when comparing new cross-validation runs. The table's historical score remains a reference, separate from the calculation using known model parameters.

The numerator in printed Eq. (15) uses an equality indicator that also counts true negatives if interpreted literally. This can produce values above one. The implementation uses the positive-class F1 for each label, $2TP/(2TP+FP+FN)$, and averages across all labels with equal weight. An empty denominator contributes zero. Exact match and Macro-F1 use the same predicted binary matrix.
