"""Reproduce 89 dyadic coefficients using high-precision exchange iteration.
Only coefficient generation uses gmpy2. The companion checker uses integers.
"""
from math import comb
from pathlib import Path
import gmpy2 as g

g.get_context().precision = 880
F = g.mpfr
m, d, bits = 168, 88, 512
def solve(rows):
    n = len(rows)
    for k in range(n):
        i = max(range(k,n), key=lambda i:abs(rows[i][k]))
        rows[k], rows[i] = rows[i], rows[k]
        pivot = rows[k]
        for i in range(k+1,n):
            a = rows[i][k] / pivot[k]
            for j in range(k+1,n+1):
                rows[i][j] -= a*pivot[j]
    x = [None]*n
    for k in reversed(range(n)):
        x[k] = (rows[k][n]-sum(rows[k][j]*x[j] for j in range(k+1,n))) / rows[k][k]
    return x

def value(a,x):
    v = a[-1]
    for c in a[-2::-1]:
        v = v*x+c
    return v

def extrema(a):
    c = [(m+j)*w for j,w in enumerate(a)]
    points = [F(1)]
    x = F(1)
    side = value(c,x)>0
    for j in range(1,2049):
        y = (3-g.cos(g.const_pi()*j/2048))/2
        if (value(c,y)>0) != side:
            l,r = x,y
            for _ in range(65):
                u = (l+r)/2
                if (value(c,u)>0)==side:
                    l = u
                else:
                    r = u
            points.append((l+r)/2)
            side = not side
        x = y
    assert len(points)==d+1
    return points+[F(2)]

# Initial projection for z=4x=6+2cos(theta) with density z^{-2}dtheta.
mom = [F(sum(comb(t,2*j)*comb(2*j,j)*6**(t-2*j)
             for j in range(t//2+1))) for t in range(513)]
b = solve([[mom[2*m+i+j-2] for j in range(d+1)]+[mom[m+i-2]] for i in range(d+1)])
a = [b[i]*4**(m+i) for i in range(d+1)]
for step in range(7):
    nodes = extrema(a)
    errs = [abs(value(a,x)*x**m-1) for x in nodes]
    print(step, float(min(errs)), float(max(errs)), flush=True)
    if max(errs)-min(errs) < F("1e-18"):
        break
    a = solve([[x**i for i in range(d+1)]+[(-1)**j*x**(-m),x**(-m)]
               for j,x in enumerate(nodes)])[:-1]
nums = [int(g.rint(c*2**bits)) for c in a]
Path(__file__).with_name('coefficients.txt').write_text(''.join(f'{c}\n' for c in nums))
