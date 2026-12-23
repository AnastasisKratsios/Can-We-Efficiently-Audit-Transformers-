"""Generate common power targets and independently evaluate the one-row Transformer.
All sampling is done here. No fitted model sees the test set.
"""
from pathlib import Path
import numpy as np
import gmpy2 as g
import csv
from math import ceil, log2
import multiprocessing as mp
import os

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'
OUT.mkdir(exist_ok=True)
GRID=4096
if np.finfo(np.longdouble).minexp > -8192 or np.finfo(np.longdouble).nmant!=63:
    raise RuntimeError('Use x86-64 Linux with 80-bit extended precision np.longdouble.')

def wide(z):
    # A 64-bit significand with a wide exponent. Round directly in MPFR
    # then convert its integer significand exactly, avoiding binary64.
    a,b=g.frexp(z)
    v=int(g.rint(g.mul_2exp(b,64)))
    return np.ldexp(np.longdouble(v),int(a)-64)

def depth(K):
    return ceil(log2(1+log2(100*K)))

def generate(K,points,bits):
    # At eta=1/2 the encoding factor sqrt(eta)*tau cancels after normalizing
    # and rescaling. E is the TWO Swish expression, not exp substituted for E.
    with g.context(g.get_context(),precision=bits):
        r=g.mpfr
        h=g.log(r(2))
        C=r(100*K)
        b=6*g.log(C)
        t=1/(C*C)
        tt=t*t/3
        scale=g.exp(b)/h
        def E(z):
            w=z-b
            return scale*(w/(1+g.exp(-w))-2*(w-h)/(1+g.exp(h-w)))
        yy=[]; ss=[]
        m=depth(K)
        for x in points:
            p=r(float(x))
            u=r(0)
            for _ in range(m):
                a=1/g.sqrt(1+tt*(p*p+u*u))
                v=u*a
                u=u+1-(E(v+t*(1-p*a))-E(v))/t
            out=E(-K*(u/g.sqrt(1+tt*(p*p+u*u))))
            assert out>0 and g.is_finite(out)
            ss.append(wide(out))
            # Exact formula F_K, using j successive squarings at the working precision.
            f=1-p
            for _ in range(K.bit_length()-1):
                f=f*f
            yy.append(wide(f))
        return np.array(yy),np.array(ss)
def sample():
    train=(np.arange(GRID)+np.random.default_rng(20261222).random(GRID))/(2*GRID)
    test=np.arange(GRID+1)/(2*GRID)
    assert np.all(test[:-1]<train) and np.all(train<test[1:])
    return train,test
def prepare(j):
    K=1<<j
    train,test=sample()
    p=np.r_[train,test]
    a,sa=generate(K,p,256)
    b,sb=generate(K,p,384)
    assert np.all(a==b) and np.all(sa==sb) and np.all(b>0)
    assert np.all(np.isfinite(sb)) and np.all(sb>0) and np.max(abs(sb/b-1))<.05
    np.savez(OUT/f'teacher_{j}.npz',train=train,test=test,ytrain=b[:GRID],ytest=b[GRID:],
             transformer_train=sb[:GRID],transformer_test=sb[GRID:])
    err=sb[GRID:]-b[GRID:]
    rel=abs(sb[GRID:].astype(np.longdouble)/b[GRID:].astype(np.longdouble)-1)
    row=dict(j=j,K=K,blocks=depth(K)+1,transformer_params=20*depth(K)+9,
             min_F=b.min(),min_S=sb.min(),max_rel=np.max(rel),mean_rel=np.mean(rel),
             mean_log10_1p_rel=np.log1p(rel).mean()/np.log(np.longdouble(10)),max_abs=np.max(abs(err)),
             rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),
             miss=int((rel>np.longdouble(1)/20).sum()),exact_power_cost=j+5,
             mismatched_roundings=int(np.count_nonzero(a!=b)+np.count_nonzero(sa!=sb)),
             zeros_train_fp64=int(np.count_nonzero(b[:GRID].astype(float)==0)),zeros_test_extended=int(np.count_nonzero(b[GRID:]==0)),zeros_xgb_train_fp32=int(np.count_nonzero(b[:GRID].astype('f')==0)))
    print(row,flush=True)
    return row
if __name__=='__main__':
    with mp.Pool(int(os.getenv('JOBS',6))) as pool:
        rows=pool.map(prepare,range(1,13))
    with (OUT/'teacher_checks.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
