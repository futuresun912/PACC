"""Integer certificate for IJCAI 2015 PACC, Section 5.1 and Eq. (14).

Run python3 synthetic_bound.py > synthetic_bound.json. Requires only NumPy
and the Python standard library. No fitted models, input files or seeds.
"""
import argparse
import json
from fractions import Fraction as F
from itertools import product

import numpy as np

UNIT = 1 << 31
ERROR = 9  # five logistic factors and four truncated multiplications


def ceil_ratio(a, b):
    return -(-a // b)


def decimal(q, digits, up):
    """Render a nonnegative rational outwards with digits after the point."""
    raw = q.numerator * 10**digits
    z = ceil_ratio(raw, q.denominator) if up else raw // q.denominator
    s = str(z).zfill(digits + 1)
    return s[:-digits] + "." + s[-digits:]


def sigmoid_table(d):
    """Lower bounds for sigmoid(k/d), in units of 2**-31, |k| <= 7d."""
    # exp(1/d) in exact rational arithmetic. Successive positive terms
    # shrink by at least a factor of two, including in the omitted tail.
    term = F(1)
    total = F(0)
    for k in range(32):
        total += term
        term /= d * (k + 1)
    scale = 1 << 96
    a = int(scale * total)
    high = scale * (total + 2 * term)
    b = ceil_ratio(high.numerator, high.denominator)

    # Outward fixed-point powers bracket exp(k/d) for each k >= 0.
    lo = hi = scale
    zero = 7 * d
    lut = np.empty(2 * zero + 1, dtype=np.int64)
    for k in range(zero + 1):
        left = UNIT * scale // (scale + hi)
        right = UNIT * lo // (scale + lo)
        if (ceil_ratio(UNIT * scale, scale + lo) - left > 1 or
                ceil_ratio(UNIT * hi, scale + hi) - right > 1):
            raise ArithmeticError("Need more precision for the sigmoid table.")
        lut[zero - k], lut[zero + k] = left, right
        lo = lo * a // scale
        hi = ceil_ratio(hi * b, scale)
    return lut


def multiply(a, b):
    return (a * b) >> 31


def joint_max(x, y, d, lut):
    """Bottom-up max-product on the five labels, with no parameter fitting."""
    def sigmoid(z):
        return lut[7 * d + z]

    u, v = x + y, x - y
    # Maximize label 5 for both assignments of label 4.
    tail = [sigmoid(abs(-2*x + y + (2*j-1)*d)) for j in (0, 1)]
    # Maximize label 4 for each possible value of label 3.
    subtree = []
    for c in (0, 1):
        z4 = -v + (2-4*c)*d
        subtree.append(np.maximum(multiply(sigmoid(-z4), tail[0]),
                                  multiply(sigmoid(z4), tail[1])))
    # Resolve the collider and its two parents together.
    best = 0
    for a, b in product((0, 1), repeat=2):
        roots = multiply(sigmoid((2*a-1)*u), sigmoid((2*b-1)*v))
        z3 = -u + (b-a)*6*d
        child = np.maximum(multiply(sigmoid(-z3), subtree[0]),
                           multiply(sigmoid(z3), subtree[1]))
        best = np.maximum(best, multiply(roots, child))
    return best


def check(lut, d):
    """Compare against direct, untruncated 32-state integer enumeration."""
    samples = [-d//2, -d//3, -1, 0, 1, d//3, d//2]
    for x, y in product(samples, repeat=2):
        lower = upper = 0
        for a, b, c, j, e in product((0, 1), repeat=5):
            z = (x+y, x-y, -x-y-6*d*a+6*d*b,
                 -x+y-4*d*c+2*d, -2*x+y+2*d*j-d)
            lo = hi = 1
            for bit, value in zip((a, b, c, j, e), z):
                q = int(lut[7*d + (2*bit-1)*value])
                lo *= q
                hi *= q+1
            lower, upper = max(lower, lo), max(upper, hi)
        best = int(joint_max(x, y, d, lut))
        if not best*UNIT**4 <= lower <= upper <= (best+ERROR)*UNIT**4:
            raise ArithmeticError("Direct enumeration and max-product disagree.")


def quadrature(m, midpoint, lut):
    d = 2 * m
    offset = int(midpoint)
    axis = np.arange(-m+offset, m+1, 2, dtype=np.int64)
    weights = np.ones_like(axis)
    if not midpoint:
        weights *= 2
        weights[[0, -1]] = 1
    total = 0
    for first in range(0, len(axis), 32):
        sl = slice(first, first+32)
        best = joint_max(axis[sl, None], axis[None, :], d, lut)
        total += int(weights[sl] @ (best @ weights))
    # Even the full tensor sum is at most (2*m)^2*2^31 <= 2^59.
    return F(total, UNIT * int(weights.sum())**2)


def cv_tail(p):
    """Upper bound using convexity, valid even with dependent test folds."""
    n, threshold = 1000, 260
    num, den = p.numerator, p.denominator
    weight = (den-num)**n
    excess = total = 0
    for k in range(n+1):
        total += weight
        excess += max(0, k-threshold)*weight
        weight = weight * (n-k)*num // ((k+1)*(den-num))
    if total != den**n:
        raise ArithmeticError("Binomial weights failed normalization.")
    return F(excess, total) / (n*F(2645, 10000)-threshold)


def certify(m):
    if not 4 <= m <= 8192:
        raise ValueError("Use a grid size between 4 and 8192.")
    lut = sigmoid_table(2*m)
    check(lut, 2*m)
    mid = quadrature(m, True, lut)
    trap = quadrature(m, False, lut)
    # The maximum joint probability plus (2*x^2 + 1.25*y^2)/2
    # is convex separately in each feature. See synthetic_bound.md.
    lower = mid - F(13, 96*m*m)
    upper = trap + F(ERROR, UNIT) + F(13, 48*m*m)
    if not 0 < lower <= upper < 1:
        raise ArithmeticError("Invalid population enclosure.")
    p = decimal(upper, 9, True)
    return dict(grid=m, sigmoid_fraction_bits=31, max_product_error_units=ERROR,
                enumeration_points=49, population_lower=decimal(lower, 12, False),
                population_upper=decimal(upper, 12, True),
                enclosure_width_upper=decimal(upper-lower, 12, True),
                cv_assumption="10 equal data-independent folds, iid rows, prespecified inductive fits",
                cv_reference="0.265", cv_rounding_threshold="0.2645",
                cv_binomial_p_upper=p, cv_tail_upper=decimal(cv_tail(F(p)), 12, True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=2048)
    print(json.dumps(certify(parser.parse_args().grid), indent=2))
