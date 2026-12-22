# Independent bound on synthetic exact match

For a fresh example from Sun and Kudo (IJCAI 2015), Section 5.1, the **optimal expected exact match lies between 0.218753607192 and 0.218753722591**. Table 1 reports 0.265. That finite-sample value exceeds the upper bound on the population mean. The calculation cannot identify the historical data, code, seed or source of the difference.

From the repository root run `python3 benchmarks/synthetic_bound.py` with NumPy. The default grid has 2,048 cells per side. All bounds round outwards, including the final decimals. The calculation uses integer and rational arithmetic and requires no model fits or random draws.

## Distribution and decision

Labels take values in $\{0,1\}$ and inputs $(x,y)$ are uniform on $[-1/2,1/2]^2$. For each binary assignment $(a,b,c,j,e)$ the five logits are

$$
(x+y,\ x-y,\ -x-y-6a+6b,\ -x+y-4c+2,\ -2x+y+2j-1).
$$

Multiply the five Bernoulli probabilities for the observed bits. Write $p$ for this product for one assignment and $g$ for the largest of the 32 products. Under Eq. (14), any decision based on the input and independent training observations has conditional probability of success at most $g$. The MAP rule achieves it. The integral of $g$ over this unit square is therefore the optimal population accuracy. Macro-F1 is a separate objective.

## Bracketing the integral

For a coordinate $i$, the second derivative of $\log p$ is bounded below by $-H_i$ where $H_i$ is one quarter of the sum of squared logit coefficients in that coordinate. This follows from $\sigma(z)(1-\sigma(z))\le 1/4$. Here $H_x=2$ and $H_y=5/4$. Since $0<p\le1$,

$$
p_{ii}=p\left[(\partial_i\log p)^2+\partial_{ii}\log p\right]\ge -H_i.
$$

Each assignment probability plus $Q=(H_x x^2+H_y y^2)/2$ is convex in each coordinate separately. Taking the pointwise maximum preserves this property, including where the maximizing assignment changes. Applying the midpoint lower and trapezoid upper inequalities in both coordinates to $g+Q$ and subtracting the exact quadratic contributions gives

$$
M_m(g)-\frac{13}{96m^2}
\le \int g \le
T_m(g)+\frac{13}{48m^2}.
$$

Here $M_m$ uses cell midpoints and $T_m$ uses vertices with tensor trapezoid weights on a uniform grid with $m$ cells per side.

## Numerical enclosure

Every grid logit equals $k/(2m)$ for an integer $k$. The first 32 terms of the exponential series at $1/(2m)$ give a rational lower bound. Twice the first omitted term bounds the remaining positive tail. Outward integer powers at scale $2^{96}$ bracket each required exponential. Monotonicity and exact division then bracket every sigmoid by adjacent multiples of $2^{-31}$ or better. The script verifies the width at every argument.

The decoder eliminates label 5, then 4, then 3 for each pair of root values before maximizing over roots. Each product of five factors has five input errors and four downward multiplications, each at most $2^{-31}$. Products with factors in $[0,1]$ accumulate at most the sum of these absolute errors, and taking a maximum preserves the bound. Thus $9\cdot2^{-31}$ covers the numerical gap in the upper integral. The lower sums already round down. The largest integer product is at most $2^{62}$, and the grid accumulation is at most $2^{59}$ for the accepted resolutions. Direct 32-state enumeration checks the elimination at 49 points.

The earlier 512-cell floating-point midpoint estimate 0.218753569888 falls inside the corresponding numerical midpoint enclosure [0.218753568986, 0.218753573178]. A midpoint approximation can fall outside the tighter interval for the integral. The earlier quadrature error bound covers this difference.

## A conditional statement about finite samples

Suppose 10,000 rows are independent draws from the stated distribution. Partition them into ten equal folds independently of the data. Fix the inductive training procedure in advance and use only training rows for fitting and tuning. Conditional on its training rows and independent random seed, a fold's number of correct test predictions $C_i$ is binomial with 1,000 trials and success probability at most $p_* = 0.218753723$. Each prediction here is a function of that fitted model and a single test input.

For $B\sim\mathrm{Binomial}(1000,p_*)$, the expected excess $E[(C_i-260)_+]$ is at most $E[(B-260)_+]$. A ten-fold mean of at least 0.2645 requires at least 264.5 correct predictions per fold on average. By convexity of the positive part and Markov's inequality,

$$
\Pr\!\left(\frac{\sum_i C_i}{10000}\ge0.2645\right)
\le \frac{E[(B-260)_+]}{264.5-260}
\le 0.000818991692.
$$

The script sums exact integer binomial weights. The argument allows dependent folds. The threshold allows rounding to 0.265. This probability bound concerns the specified experiment only. It does not cover data-dependent partitions, selection after inspecting test scores, or a different generator. Historical conditions are unknown.
