# Methods and reproduction choices

## Structure learning and fitting

1. Section 4.1. For a regular task split the outer training set into a fit part and a holdout. Use only the fit part to learn scaling, independent binary logistic classifiers and all ordered one-parent logistic classifiers. For each ordered pair and holdout feature vector, use the parent's fitted Bernoulli probabilities to weight the two KL divergences from the child conditional distributions to its independent estimate. Average over holdout features and both directions. Holdout responses are unnecessary. Set weights involving a constant fit response to zero. The five large tasks use empirical marginal MI as in Section 5.
2. Section 4.2. A maximum-weight tree gives the undirected edges. The asymptotic likelihood-ratio test for zero marginal MI between neighbors provides candidate incoming pairs. A dynamic program chooses compatible directions. Read [the orientation specification](controls.md) for the score and limitations. Multiple parents model a conditional dependence involving more than two labels. Edge directions alone cannot establish causality.
3. Equations 11–12. Refit using all outer training rows. Each binary logistic node observes X and the true training values of its parents. Minimize summed logistic loss plus half of lambda times the squared slopes, including parent coefficients. Intercepts are unpenalized. Drop training-constant features, encode declared categories and standardize nonbinary columns. An unseen category has zero active indicators. Constant responses get log odds of +35 or −35. These are explicit numerical choices where the article leaves implementation details open.
4. The optimizer performs limited-memory BFGS with separate line searches and convergence tests for the responses. It reuses matrix products and a covariance preconditioner for moderate dense designs, batches conditional candidate fits and retires solved columns. Each stopping residual is the final infinity norm of the gradient divided by the larger of 1 and its initial infinity norm in centered coordinates. The returned parameters can be approximate. See model.node.diagnostics and model.graph.search.iterationLimitHits. The latter counts nonconstant ordered conditional fits above tolerance at the budget. The baseLimitHits and maxGradient fields also cover the independent models. The strict audit rejects unfinished models. Each conditional fit starts from the corresponding independent solution with a zero parent coefficient. Its loss includes the initial slope penalty, and its stopping criterion uses the original intercept-only gradient. The centered design and covariance factor are reused across the pair batches. The same stopping rule applies to cold and warm starts.
5. Equation 13. Conditional probability tables use observed test features and every possible assignment of model parents. They never use test labels. A factor is attached to the child and each parent. Contracting each factor with its child gives the undirected skeleton, so the factor graph has no cycles. The upward max-sum pass stores the maximizing local assignments for both possible separator values. Backtracking from a maximizing root yields one globally consistent label vector. A separate sum-product pass produces marginal probabilities on request. Treating siblings of a collider as independent maximization problems would be incorrect.

## Configuration

Pass a scalar struct as the third argument of PACC_train. Unknown fields fail validation.

| Field | Default | Use |
|---|---|---|
| mode | paper | paper or enhanced |
| structure | auto | conditional for up to 45 labels, marginal otherwise. Can be overridden |
| maxParents | 3 | Local parent cap from 1 to 10. Larger caps raise the prediction cost |
| alpha | 0.05 | A p-value below alpha rejects an incoming pair |
| lambda | 1 | L2 weight for summed negative log-likelihood |
| holdout | 0.25 | Internal fraction for conditional MI |
| seed | 17 | Inner shuffle and landmark sampling. The outer split has its own seed |
| steps, tolerance | 600, 1e-5 | Final optimizer budget and relative gradient target |
| structureSteps, structureTolerance | 400, 1e-3 | Structure search optimizer settings |
| categorical | [] | One-based nominal feature indices |
| batchSize | 1024 | Upper limit on prediction rows per block |
| landmarks | 1024 | Maximum number of landmarks in the approximate kernel |

## Enhanced distribution and decisions

The optional extension estimates feature evidence q for all labels with shared kernel ridge regression. All transformations, centers, neighbor candidates, response frequencies and conditional fits come from the current training fold.

- For binary inputs normalize rows by their Euclidean norm and use the kernel 1 + 0.8 s + 0.2 s² with inner product s.
- Otherwise clip scaled coordinates at ±5, divide by the square root of the active dimension and use the kernel 1 + 0.5 exp(−D) + 0.35 exp(−D/4) + 0.15 s, with squared Euclidean distance D.
- Solve the kernel ridge system with diagonal shift 0.18. For more than 5,400 training examples compute a Nyström approximation, accumulating normal equations in blocks over all training rows. In the large nonbinary case use 10% clipped kernel evidence and 90% evidence from the 12 nearest training examples with weights proportional to exp(−6D). Memory and prediction cost can grow substantially in this setting. Queries are processed in blocks of 96. With no native mink, a stable block-minimum search updates only the winning block for the next neighbor. Exact ties prefer the earlier training row.
- For each nonconstant label and parent assignment, mix its conference conditional probability p with q, then use logit(w p + (1 − w) q) − logit(t) as the new conditional log odds. Clip the probability to [1e−12, 1 − 1e−12]. The fixed weights and thresholds in [pacc_policy.m](../private/pacc_policy.m) depend on the input family and training prevalence. They favor recall for rare labels. This is a normalized alternative joint model, with no guarantee that its marginals are calibrated.
- When all training responses are nonempty and the unconstrained optimum is empty, compute the highest-probability nonempty assignment. The first change from all zero occurs at a traversal root or a factor with zero separator. The best extension of each change is available from the max-sum messages. In independent branches, any additional deviation can only decrease the score. Maximizing over these first changes gives the constrained optimum. Sample support alone cannot rule out genuinely empty future responses. Use the paper configuration when this assumption is inappropriate.

The package reports unconstrained enhanced scores as a separate ablation. The auxiliary-only comparison removes all logistic terms, leaves the same class offsets, kernel, neighbors and decision rule, and scores independent labels. This removes both logistic feature evidence and parent effects. BR versus conference PACC is the closer control for adding the graph to logistic classification.

## Cost and scope

For L labels and maximum indegree r, the table width for node j is 2 raised to its parent count r_j. For a single example after computing the node scores, the factor passes take order sum_j (1 + r_j) 2^(1 + r_j) time. With r fixed the decoder scales linearly in L. It never builds a 2^L table. The exponential dependence on r remains. Default orientation enumerates compatible sets up to triples and is exact for its stated score. The dense spanning-tree search takes order L² time and storage for the weights. Conditional structure estimation performs L(L−1) directed pair fits and L independent fits. These costs are separate from prediction. The optional kernel and nearest-neighbor calculations have their own costs.

The implementation provides exact discrete inference for the fitted conditionals. It does not guarantee a uniquely identifiable orientation, globally optimal structure for the unknown population, fully converged logistic fits at a finite iteration limit or optimal test Macro-F1.
