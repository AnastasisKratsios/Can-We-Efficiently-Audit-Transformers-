"""Exact arithmetic checks for Appendices A.2 and B.1. Python 3, standard library."""
from fractions import Fraction as Q
from pathlib import Path
import csv


def crossovers():
    counts = []
    for L, lower in enumerate([324, 764, 1729, 3824, 8342, 18029], 9):
        q = 2**(L - 2)
        B, C = L * (84 * L - 29), 1 + L * (q + 6)
        # ceil(L(q/2 - 7) / log2(3)) checked with integers.
        d = q // 2 - 7
        assert 3**(lower - 1) < 2**(L * d) <= 3**lower
        assert (C > B) == (L >= 12)
        assert (lower > B) == (L >= 14)
        if L == 14:
            assert 3**B * 2**3122 < 2**(L * d)
            # (1147 log2(3) + 1) / 2041 < 892/1000
            assert B % L == 0
            assert 3**(1000 * (B // L)) * 2**1000 < 2**(892 * d)
        counts.append((L, q, lower, B, C))
    table = Path(__file__).with_name("crossover.csv")
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["L", "q", "s_lb", "B_L", "C_L"])
        writer.writerows(counts)
    print("Certified 12 <= min {L >= 9 : B_L < G_L} <= 14.")


def floor64():
    # At greater L, n increases and the upper bound only decreases.
    n, M = 2**128, 2**16
    x = 750
    z = Q(x**3, 6 * M**2) + Q(x**2, n)
    assert z < Q(17, 1000)
    # exp(z) <= 1/(1-z) for 0 <= z < 1.
    assert Q(19, 20) < 1 / Q(102, 100)
    assert 1 / ((1 - z) * Q(98, 100)) < Q(21, 20)
    # A finite sum proves a lower bound on e, avoiding tiny floating values.
    import math
    e_lower = sum((Q(1, math.factorial(j)) for j in range(10)), Q(0))
    assert e_lower**750 > Q(102, 100) * 20 * 2**1074
    # Check the Horner identity at rational inputs, before the squaring chain.
    for j in range(129):
        p = Q(j, 256)
        t = n * p / M
        assert 1 + p * (Q(n, M) + Q(n*n, 2*M*M) * p) == 1 + t + t*t/2
    assert 1 + 3 + 2 + 2 + 16 + 1 == 25
    print("Certified the near and tail constants for the exact-real 25-operation formula.")


if __name__ == "__main__":
    crossovers()
    floor64()
