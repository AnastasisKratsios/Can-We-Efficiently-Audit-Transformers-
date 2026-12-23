"""Fit positive shifted-basis polynomials by squared relative error. No test-set selection."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var] = '1'
from pathlib import Path
import math
import numpy as np
import scipy
from scipy.optimize import nnls
import mpmath as mp
import csv, json

OUT = Path(__file__).resolve().parent
N = 4096
p_train = (np.arange(N)+np.random.default_rng(20261222).random(N))/(2*N)
p_test = np.arange(N+1)/(2*N)
assert np.all(p_test[:-1] < p_train) and np.all(p_train < p_test[1:])
assert np.finfo(np.longdouble).minexp <= -8192

def ratios(p, K, order):
    """Entries z^j/(1+z)^K in extended precision, where z=1-2p."""
    z = 1-2*p.astype(np.longdouble)
    return (z[:,None]**np.arange(order)[None,:])/((1+z)**K)[:,None]

def metrics(ratio):
    e = abs(ratio-1)
    return [int((e>np.longdouble(1)/20).sum()),float(100*(e>np.longdouble(1)/20).mean()),
            float(e.max()),float(np.sqrt(np.mean(e**2)))]

out = []
coefs = {}
print('NumPy',np.__version__,'SciPy',scipy.__version__)
for power in range(1,13):
    K = 2**power
    P = 89 if K<=256 else 109
    X = ratios(p_train, K, P)
    scale = X.max(axis=0)
    Z = np.asarray(X/scale,dtype=float)
    # Every column scaling is determined on the training set only.
    beta,residual = nnls(Z, np.ones(N), maxiter=20000)
    coeff = beta.astype(np.longdouble)/scale
    train = X @ coeff
    pred = ratios(p_test,K,P) @ coeff
    count,percent,emax,erms = metrics(pred)
    coef = np.ldexp(coeff, -K)
    coefs[K] = [np.format_float_scientific(x, precision=23, unique=False) for x in coef]
    # Check every point from serialized coefficients independently by 80-digit Horner.
    with mp.workdps(80):
        sparse = [(j,mp.mpf(t)) for j,t in enumerate(coefs[K]) if coef[j]!=0]
        newerr = []
        for j in range(N+1):
            z=mp.mpf(N-j)/N
            approx=mp.fsum(c*z**i for i,c in sparse)
            newerr.append(abs(approx/((1+z)/2)**K-1))
        assert sum(e>mp.mpf(1)/20 for e in newerr)==count
        true_max = float(max(newerr))
        assert abs(true_max-emax)<1.e-12*max(1.,emax)
    out.append([K,P,len(sparse),metrics(train)[-1],count,percent,true_max,erms])
    print(out[-1],flush=True)
with open(OUT/'positive_polynomial.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['K','available_coefficients','positive_coefficients','train_relative_rmse',
        'test_misses','test_miss_pct','test_max_relative_error','test_relative_rmse'])
    w.writerows(out)
(OUT/'coefficients.json').write_text(json.dumps(coefs,indent=1))
