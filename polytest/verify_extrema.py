"""Integer-only certificate for P(p) = sum_i c_i (1-p)^(88-i) / 2^512.

For x=1/(1-p) in [1,2], the relative residual is
R(x)=x^168 sum_i c_i x^i / 2^512 - 1.
The derivative is x^167 times a degree-88 polynomial divided by 2^512.
We isolate all 88 roots by sign changes using integer arithmetic.
Write R((3+t)/2) in the Chebyshev basis. Its coefficients have absolute
value at most twice the supremum norm, and |T_j'| <= j^2 on [-1,1].
Thus max |R'| <= C max |R| for C=4*sum(j^2,1<=j<=256).
An extremum sampled within 1/q keeps at least 1-C/q of its magnitude.
Alternating residuals at 90 ordered points also certify a lower bound
for every degree-88 candidate by the intermediate value theorem.
"""
from pathlib import Path
from fractions import Fraction
c = list(map(int, Path(__file__).with_name('coefficients.txt').read_text().split()))
assert len(c)==89 and c[-1] != 0
d = [(168+i)*v for i,v in enumerate(c)]
bits = 64
C = 4 * sum(j*j for j in range(1,257))
q = 1 << bits
def hom(a, t):
    # q^88 sum_i a_i (t/q)^i
    v = a[-1]
    for j, u in enumerate(a[-2::-1], 1):
        v = v*t+(u << (j*bits))
    return v

def sign(t):
    v=hom(d,t)
    assert v != 0
    return v>0

points=[q]
a=q
left=sign(a)
for j in range(1,2049):
    b=2*q-((2048-j)**2 << (bits-22))
    right=sign(b)
    if right!=left:
        l,r=a,b
        while r-l>1:
            h=(l+r)//2
            if sign(h)==left: l=h
            else: r=h
        assert sign(l)!=sign(r)
        points.append(l)
    a,left=b,right
points.append(2*q)
assert len(points)==90 and all(v-u>1 for u,v in zip(points,points[1:]))
den=1 << (512+256*bits)
vals=[hom(c,t)*t**168-den for t in points]
assert all((a>0)!=(b>0) for a,b in zip(vals,vals[1:]))
lo=Fraction(min(map(abs,vals)),den)
hi=Fraction(max(map(abs,vals))*q,den*(q-C))
assert Fraction(100155812,10**12)<lo<=hi<Fraction(100155813,10**12)
print('88 derivative roots isolated and 90 alternating signed values verified.')
print('0.000100155812 < minimax error <= achieved error < 0.000100155813')

# Also certify alternation on dyadic points in the original p coordinate.
# Use p=s/q with integer numerator s=floor(q*(1-1/x)).
samples = [q*(t-q)//t for t in points]
assert all(u<v for u,v in zip(samples,samples[1:]))
witness = []
for s, v in zip(samples,vals):
    u = q-s
    # Multiply P(p) and F_256(p) by 2^512 q^256.
    num = sum(a * u**(88-i) * q**(168+i) for i,a in enumerate(c))
    target = 2**512 * u**256
    assert (num>target)==(v>0)
    assert abs(num-target)*10**12 > 100155812*target
    witness.append(f'{s},{q},{1 if num>target else -1}')
Path(__file__).with_name('alternation.csv').write_text('p_numerator,p_denominator,residual_sign\n'+'\n'.join(witness)+'\n')
print('Lower bound confirmed on 90 dyadic points p in [0,1/2].')
