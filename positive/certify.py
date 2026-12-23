"""Exact uniform certification in the Bernstein basis for the serialized K=128 fit."""
from fractions import Fraction
from pathlib import Path
from math import comb
import json

root = Path(__file__).resolve().parent
K = 128
a = [Fraction(s) for s in json.loads((root/'coefficients.json').read_text())[str(K)]]
b = [2**(K-i) * sum(a[j]*comb(i,j)/comb(K,j)
        for j in range(min(i+1,len(a)))) for i in range(K+1)]
print('Before subdivision',float(max(abs(s-1) for s in b)))
def split(c):
    left, right = [c[0]], [c[-1]]
    while len(c)>1:
        c=[(x+y)/2 for x,y in zip(c,c[1:])]
        left.append(c[0])
        right.append(c[-1])
    return left, right[::-1]
pieces = [b]
for depth in range(4):
    cert = max(abs(s-1) for q in pieces for s in q)
    print(depth, 'dyadic subdivisions, error at most', float(cert))
    if cert < Fraction(1,10**13):
        break
    pieces=[c for x in pieces for c in split(x)]
assert cert < Fraction(1,10**13)
print('Certified by exact rational inequalities.')
