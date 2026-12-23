# %% [markdown]
# # Exponential separation and Swish ablations
#
# This notebook reproduces Section 4. All weights come from the realization
# lemma. There is no training, random sampling, or external data.
#
# 1. Compute the cost bounds and check the explicit maps on a fixed grid.
# 2. Separate rounding the target, storing the weights, and executing
#    the forward pass in binary64.
# 3. Keep the output block fixed and remove Newton updates.
#
# Run all cells in order. The script uses the same cells. Outputs go to
# the results directory in the working directory. Use the environment
# described in the supplement for the closest match to the binary64 table.
# The last bits of exponential evaluations can depend on the numerical
# library and machine.
# %%
import csv
import math
import platform
from pathlib import Path
from copy import copy
from collections import defaultdict

import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.colors import LinearSegmentedColormap

OUT = Path("results")
OUT.mkdir(exist_ok=True)
R = mp.mpf
eta = R("0.5")
GRID = tuple(R(i) / 256 for i in range(129))
DIGITS = {9: 220, 10: 380, 11: 700, 12: 1320, 13: 2550}
SMALL_Q = tuple(range(2, 41, 2))
print("Python", platform.python_version(), " NumPy", np.__version__,
      " mpmath", mp.__version__, mp.libmp.BACKEND, " Matplotlib", matplotlib.__version__)

def save_csv(name, records):
    with (OUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def fmt(v):
    return mp.nstr(v, 16)  # retain tiny values as text

def fail(e):
    return int(not mp.isfinite(e) or e > R(1)/20)

def log_error(e):
    # Recover with expm1. A prefix can have relative error above exp(10^580).
    return fmt(mp.log1p(e)) if mp.isfinite(e) else "inf"

def show_headers(records, columns):
    print("  ".join(k.rjust(w) for k,w in columns))
    for row in records:
        print("  ".join(str(row[k]).rjust(w) for k,w in columns))

def display_figure(stem, fig):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / (stem + "." + ext), dpi=240, bbox_inches="tight",
                    pad_inches=0.045, facecolor="white")
    plt.close(fig)
    try:
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            display(Image(filename=str(OUT / (stem + ".png")), width=940))
    except ImportError:
        pass

# %% [markdown]
# ## 1. Costs at fixed relative error
#
# For $L=9,\ldots,26$, take $H=L$, $q=2^{L-2}$ and $n=2^q$. Advancing
# by one block squares $n$. Fix $k=r_\star=2$. The scalar schedule charges
# two embedding products, $L-1$ updates of 84 operations, 52 operations
# in the last block and one readout product per token. Its budget $B_L$
# is an upper bound on work. The classical construction charges one shared
# scaling constant and per token one input, four gates for $1-p$, $q$
# unary squares and a final multiplication. Its cost is $C_L$.
#
# On the diagonal, any circuit attaining 5% relative error against the
# stack also attains relative error at most $41/400$ against $F_n$.
# With $s$ paid gates the graph bound gives $D=4(128)^s=2^{2+7s}$.
# The variation lemma gives
# $2^q\le 240D^3\ln(2D)<240(3+7s)2^{6+21s}$.
# The least integer satisfying the resulting necessary condition bounds the
# optimum from below. We do not search for an optimal circuit.
# %%
def capacity(s):
    """Upper bound on q for s paid gates, using integer arithmetic."""
    return 6 + 21*s + (240*(3 + 7*s)).bit_length() - 1

def gate_bound(q):
    low, high = -1, q
    while high > low + 1:
        mid = (low + high)//2
        if capacity(mid) < q:
            low = mid
        else:
            high = mid
    assert capacity(high) >= q and (not high or capacity(high-1) < q)
    return high

def costs(L):
    H, q = L, 1 << (L-2)
    budget = H * (2 + (L-1)*(34+12+4*5+16+2) + (34+4+2*5+3+1) + 1)
    upper = 1 + H*(1+4+q+1)
    lower = gate_bound(q)
    assert budget == L*(84*L-29) and budget > 20*L-11 and lower <= upper
    return dict(L=L, H=H, log2_n=q, size=20*L-11, stack_budget=budget,
                scaled_power_cost=upper, paid_gate_lower=lower,
                ratio_lower=lower/budget, ratio_upper=upper/budget)

counts = [costs(L) for L in range(9, 27)]
assert [r["L"] for r in counts if r["ratio_upper"]>1] == list(range(12,27))
assert [r["L"] for r in counts if r["ratio_lower"]>1] == list(range(22,27))
save_csv("costs.csv", counts)
show_headers([r for r in counts if r["L"] in [9,10,11,12,13,21,22,26]],
             [("L",2),("log2_n",9),("stack_budget",12),("scaled_power_cost",17),
              ("paid_gate_lower",15)])

# %% [markdown]
# ### Sparse forward pass
#
# The attention branches vanish. Each row is processed independently with
# the same parameters. We evaluate the six coordinates, normalization,
# affine maps, four Swish units per update, and the two-unit output block
# explicitly. Reading extra prefixes in the experiment does not contribute
# to the budget of a single forward pass. Parameter counts charge identical
# entries in different blocks separately.
# %%
def nnz(*args):
    return sum(sum(v != 0 for v in A.values()) for A in args)

def linear(x, d, A, b=None, fp64=False):
    y = np.zeros(d) if fp64 else [R(0)]*d
    for i, a in (b or {}).items():
        y[i] = float(a) if fp64 else a
    for (i,j), a in A.items():
        y[i] += (float(a) if fp64 else a)*x[j]
    return y

def ln(x):
    mean = mp.fsum(x)/len(x)
    z = [v-mean for v in x]
    sd = mp.sqrt(eta + mp.fsum(v*v for v in z)/len(z))
    return [v/sd for v in z]

def sw(x):
    return x*(1/(1+mp.exp(-x)))

class Stack:
    """Evaluate every prefix with its own copy of the same last block."""
    def __init__(self,n):
        C = 100*n
        tau = 1/R(C)**2
        g = mp.sqrt(eta)*tau
        h,b = mp.log(2),6*mp.log(C)
        a,r = R(C)**6/h,1/tau
        self.m = int(mp.ceil(mp.log(1+mp.log(C,2),2)))
        self.E = {(0,0):g,(1,0):-g}
        self.U = {(i,2):r for i in range(4)}
        self.U.update({(0,0):R(-1),(1,0):R(-1)})
        self.b = {0:tau-b,1:tau-b-h,2:-b,3:-b-h}
        self.W = {(j,i):sign*g*a*v/tau for j,sign in [(2,1),(3,-1)]
                  for i,v in enumerate([-1,2,1,-2])}
        self.c = {2:g,3:-g}
        self.D = {(0,2):-n*r,(1,2):-n*r}
        self.d = {0:-b,1:-b-h}
        self.B = {(4,0):g*a,(4,1):-2*g*a}
        self.read = {(0,4):1/g}
        self.base = nnz(self.E,self.D,self.d,self.B,self.read)
        self.step = nnz(self.U,self.b,self.W,self.c)
        assert (self.step,self.base)==(20,9)

    def P(self,j):
        return self.base+j*self.step

    def quantized(self, promote):
        """Round coefficients once. Optionally promote them back exactly."""
        out = copy(self)
        for key, matrix in vars(self).items():
            if not isinstance(matrix, dict):
                continue
            values = {i: float(v) for i,v in matrix.items()}
            if not all(math.isfinite(a) for a in values.values()):
                return None
            if promote:
                values = {i: R(v) for i,v in values.items()}
            setattr(out, key, values)
        return out

    def depths(self,p,prefixes=True):
        x = linear([p],6,self.E)
        for j in range(self.m+1):
            z = ln(x)
            if prefixes or j==self.m:
                last = linear([sw(v) for v in linear(z,2,self.D,self.d)],6,self.B)
                yield linear([v+w for v,w in zip(x,last)],1,self.read)[0]
            if j<self.m:
                y = linear([sw(v) for v in linear(z,4,self.U,self.b)],6,self.W,self.c)
                x = [v+w for v,w in zip(x,y)]

    def binary64(self,p):
        def lin(x,d,A,b=None):
            return linear(x,d,A,b,fp64=True)
        with np.errstate(all='ignore'):
            x = lin([float(p)],6,self.E)
            for j in range(self.m+1):
                z = x-x.mean()
                z = z/np.sqrt(.5+np.mean(z*z))
                if j<self.m:
                    w = lin(z,4,self.U,self.b)
                    x += lin(w/(1+np.exp(-w)),6,self.W,self.c)
                else:
                    w = lin(z,2,self.D,self.d)
                    x += lin(w/(1+np.exp(-w)),6,self.B)
            return float(lin(x,1,self.read)[0])

# %% [markdown]
# ### Checking both explicit approximations
#
# At $p=i/256$, $0\le i\le128$, the first metric compares $S_n$ with
# $F_n=(1-p)^n$. The second compares $g_n=(399/400)F_n$ evaluated by
# repeated squaring with $S_n$. Their denominators differ. Scaling by
# $399/400=(19/20)(21/20)$ transfers the relative guarantee in the desired
# direction. We retain every prefix for the depth ablation below.
# Each case is repeated with 60 additional decimal digits. Neither test is
# a certificate of uniform error on the continuous interval.
# %%
def evaluate_case(q, digits, theorem_L=None):
    n = 1 << q
    with mp.workdps(digits):
        net = Stack(n)
        m = net.m
        if theorem_L is not None:
            assert m+1 == theorem_L and net.P(m) == 20*theorem_L-11
        metadata = dict(log2_n=q, full_blocks=m+1, digits=digits)
        errors = [[] for j in range(m+1)]
        relative_to_stack = [[] for j in range(m+1)]
        scaled, power, full_grid, prefixes = [], [], [], []
        for i,p in enumerate(GRID):
            f = mp.power(1-p,n)
            outputs = list(net.depths(p))
            t = outputs[-1]
            assert f>0 and all(y>0 and mp.isfinite(y) for y in outputs)
            if i in (0,64,128):
                assert t == next(net.depths(p, prefixes=False))
            row = dict(**metadata, i=i, p=float(p))
            for j,y in enumerate(outputs):
                e = abs(y/f-1)
                d = abs(y/t-1)
                errors[j].append(e)
                relative_to_stack[j].append(d)
                prefixes.append(dict(**row, updates=j, removed=m-j,
                                     log1p_error_F=log_error(e), fail_F=fail(e),
                                     log1p_error_S=log_error(d), fail_S=fail(d)))
            if theorem_L is not None:
                y = 1-p
                for _ in range(q):
                    y = y*y
                g = (R(399)/400)*y
                assert mp.isfinite(g) and g>0
                scaled.append(abs(g/t-1))
                power.append(abs(y/f-1))
                full_grid.append(dict(**row, rel_S_over_F=fmt(errors[m][-1]),
                                      rel_g_over_S=fmt(scaled[-1]), rel_power_over_F=fmt(power[-1])))
        summaries = []
        for j,err in enumerate(errors):
            failures = [i for i,e in enumerate(err) if fail(e)]
            summaries.append(dict(**metadata, updates=j, removed=m-j, blocks=j+1,
                                  size=net.P(j), budget_per_row=84*j+55,
                                  points=len(GRID), fail_F=len(failures),
                                  first_failed_i=failures[0] if failures else "",
                                  max_log1p_error_F=log_error(max(err)),
                                  fail_S=sum(map(fail,relative_to_stack[j])),
                                  max_log1p_error_S=log_error(max(relative_to_stack[j]))))
        assert not fail(max(errors[m]))
        full = None
        if theorem_L is not None:
            assert not fail(max(scaled))
            full = dict(**metadata, H=theorem_L, points=len(GRID),
                        fail_S_over_F=sum(map(fail,errors[m])), fail_g_over_S=sum(map(fail,scaled)),
                        max_rel_S_over_F=fmt(max(errors[m])), max_rel_g_over_S=fmt(max(scaled)),
                        max_rel_power_over_F=fmt(max(power)))
        return dict(summary=full, grid=full_grid, depth=summaries, prefix_grid=prefixes,
                    residuals=errors[m]+scaled)

def depth_sweep():
    main, points, reduced, ablation = [], [], [], []
    for L, digits in DIGITS.items():
        q = 1 << (L-2)
        a = evaluate_case(q, digits, L)
        b = evaluate_case(q, digits+60, L)
        with mp.workdps(digits+60):
            for x,y in zip(a["residuals"],b["residuals"]):
                assert abs(x-y) <= R("1e-10")*max(x,y)
        assert [(r["fail_F"],r["fail_S"]) for r in a["prefix_grid"]] == [
               (r["fail_F"],r["fail_S"]) for r in b["prefix_grid"]]
        for run in (a,b):
            main.append(run["summary"])
            points.extend(run["grid"])
            reduced.extend(run["depth"])
            ablation.extend(run["prefix_grid"])
        print("Checked L =", L, "at", digits, "and", digits+60, "digits.", flush=True)
    save_csv("accuracy.csv", main)
    save_csv("accuracy_grid.csv", points)
    return main, reduced, ablation

accuracy, depth_rows, prefix_rows = depth_sweep()
show_headers(accuracy[::2], [("full_blocks",11),("digits",6),("fail_S_over_F",13),
                            ("fail_g_over_S",13),("max_rel_S_over_F",23),("max_rel_g_over_S",17)])


# %% [markdown]
# ### Cost comparison
#
# Left, the two specified evaluations. Right, the band contains the unknown
# minimum classical cost divided by the specified Transformer budget. A ratio
# above one favours the Transformer. The band shows the gap between two
# analytical bounds. Costs are deterministic and the accuracy checks use
# every point in a fixed grid, so no sampling error bars are defined here.
# %%
ink, gray = "#122B42", "#41596B"
blue, rust, violet = "#00689C", "#B4470A", "#654197"
plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":8.2, "mathtext.fontset":"dejavusans",
    "axes.labelcolor":ink, "text.color":ink, "axes.titlecolor":ink,
    "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":"#A0B4C1",
    "axes.linewidth":0.65, "pdf.fonttype":42, "xtick.color":gray, "ytick.color":gray,
    "xtick.labelsize":7.7, "ytick.labelsize":7.7, "axes.titleweight":"bold",
    "axes.titlesize":9.1, "legend.fontsize":7.65,
})

def plot_costs(data):
    L, W, C, lo, hi = (np.array([r[key] for r in data]) for key in
        ("L","stack_budget","scaled_power_cost","ratio_lower","ratio_upper"))
    fig,(a,b) = plt.subplots(1,2,figsize=(7.3,2.94),gridspec_kw={"width_ratios":[1,1.26]})
    fig.subplots_adjust(left=.075,right=.983,top=.775,bottom=.168,wspace=.31)
    for ax in [a,b]:
        ax.grid(axis="y",color="#D8E2EA",lw=.52)
        ax.set_axisbelow(True)
        ax.tick_params(length=2,pad=2.5)
        ax.set_xlabel("Blocks $L$  ($H=L$)",labelpad=3)
    a.set_title("(a)  Cost of the two constructions",loc="left",pad=26)
    b.set_title("(b)  Bounds on the minimum classical cost",loc="left",pad=26)
    a.plot(L[:5], W[:5]/1000, "o-", lw=1.75, ms=4.5, color=blue, label="Transformer", zorder=3)
    a.plot(L[:5], C[:5]/1000, "s-", lw=1.75, ms=4, color=rust, label=r"Explicit $\mathbb{G}$-circuit", zorder=4)
    a.set(xticks=L[:5],xlim=(8.8,13.23),ylim=(0,30),yticks=range(0,31,5))
    a.set_ylabel("Cost (thousands)",labelpad=3)
    a.axvline(12,color="#748C9D",ls=":",lw=.85)
    a.annotate("Lower Transformer cost\nfrom $L=12$", (12,C[3]/1000),xytext=(9.03,22.1),
               va="center",fontsize=8, color=blue,
               arrowprops=dict(arrowstyle="->",lw=.85,color=blue,connectionstyle="arc3,rad=-.14",shrinkB=5))
    b.set_yscale("log")
    b.set(xticks=[9,12,14,16,18,20,22,24,26],xlim=(8.7,26.43),ylim=(3e-4,2e4))
    b.set_yticks(10.**np.arange(-3,5))
    b.yaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:
       "1" if x==1 else r"$10^{%d}$"%int(round(np.log10(x)))))
    b.set_ylabel("Classical cost / Transformer budget",labelpad=2)
    b.fill_between(L,lo,hi,color="#E4EDF4",zorder=1)
    b.axhline(1,color=ink,ls="--",lw=1,zorder=2)
    b.plot(L,hi,"s-",color=rust,lw=1.55,ms=3.2,label=r"$\mathbb{G}$-circuit upper bound",zorder=3)
    b.plot(L,lo,"o-",color=violet,lw=1.55,ms=3.5,label=r"$\mathbb{G}$-circuit lower bound",zorder=3)
    b.axvline(22,color="#748C9D",ls=":",lw=.85)
    b.annotate("Every admissible circuit\ncosts more for $L\\geq 22$",xy=(22,lo[13]),
               xytext=(17.52,.012),bbox=dict(facecolor="white",edgecolor="none",pad=.9),
               ha="left",va="center",color=violet,fontsize=7.85,
               arrowprops=dict(arrowstyle="->",lw=.9,color=violet,connectionstyle="arc3,rad=.2",shrinkB=4))
    b.text(9.08,1.55,"Equal cost",color=ink,fontsize=7.15)
    for ax in [a,b]:
        ax.legend(frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(-.025,1),
                  columnspacing=.8,handlelength=1.65,handletextpad=.38,borderaxespad=.24)
    display_figure("Depth_Separation",fig)

plot_costs(counts)

# %% [markdown]
# ## 2. Binary64
#
# Use the smaller powers $n=2^q$ for $q=2,4,\ldots,40$. These include a
# range where the target stays within binary64 range. Hold the input and
# depth fixed. For each row, always compare with the 100-digit $F_n$.
#
# | Evaluation | Question |
# |---|---|
# | Transformer at 100 digits | Does the construction pass before rounding? |
# | Round only the reference $F_n$ | Can the output format alone meet the tolerance? |
# | Binary64 weights evaluated at 100 digits | Does storing the weights lose accuracy? |
# | Binary64 weights and operations | Does the direct binary64 implementation pass? |
#
# The third and fourth evaluations start with the same rounded coefficients.
# Cancellation and arithmetic roundoff may reinforce or offset each other.
# We count all misses, including nonfinite results. We separately inspect
# coefficient range for the five larger cases in the theorem sweep.
# %%
def precision_sweep():
    summaries, raw = [], []
    tags = ("high", "target64", "weights64", "all64")
    with mp.workdps(100):
        for q in SMALL_Q:
            n = 1 << q
            net = Stack(n)
            stored, binary = net.quantized(True), net.quantized(False)
            assert stored is not None and binary is not None
            cases = []
            for i,p in enumerate(GRID):
                f = mp.power(1-p,n)
                values = (next(net.depths(p,False)), R(float(f)),
                          next(stored.depths(p,False)), R(binary.binary64(p)))
                case = dict(log2_n=q, n=n, updates=net.m, i=i, p=float(p))
                for tag,val in zip(tags,values):
                    e = abs(val/f-1) if mp.isfinite(val) else mp.inf
                    case["fail_"+tag] = fail(e)
                    case["log1p_error_"+tag] = log_error(e)
                    case["zero_"+tag] = int(val==0)
                    case["nonfinite_"+tag] = int(not mp.isfinite(val))
                case["prediction64"] = repr(float(values[-1]))
                cases.append(case)
            raw.extend(cases)
            row = dict(log2_n=q, n=n, updates=net.m, points=len(cases))
            for metric in ("fail_", "zero_", "nonfinite_"):
                for tag in tags:
                    key = metric+tag
                    row[key] = sum(r[key] for r in cases)
            assert row["fail_high"] == 0
            summaries.append(row)
    save_csv("binary64.csv", summaries)
    save_csv("binary64_grid.csv", raw)
    return summaries

precision = precision_sweep()
measures = ["fail_high","fail_target64","fail_weights64","fail_all64","zero_all64"]
precision_table = []
for name, group in [("256",[precision[3]]),("1024",[precision[4]]),("all",precision)]:
    precision_table.append(dict(n=name, points=sum(r["points"] for r in group),
                            **{k:sum(r[k] for r in group) for k in measures}))
show_headers(precision_table,[("n",5),("points",6)]+[(k,len(k)) for k in measures])
print("First n with any binary64 miss:", next((r["n"] for r in precision if r["fail_all64"]),None))

# %% [markdown]
# **Range of the coefficients.** At the theorem scales, the largest
# magnitude in an update is $2\sqrt{\eta}(100n)^6/\log 2$.
# Check whether that stored number is finite, and whether the two
# biases $\tau-b$ and $-b$ still differ after rounding. This check
# requires no forward pass at an unrepresentable scale.
# %%
def coefficient_sweep():
    rows = []
    for L,digits in DIGITS.items():
        q = 1 << (L-2)
        with mp.workdps(digits):
            net = Stack(1 << q)
            largest = max(abs(x) for v in vars(net).values() if isinstance(v,dict) for x in v.values())
            tau = R(1)/(100*(1<<q))**2
            assert mp.almosteq(largest, 2*mp.sqrt(eta)*(100*R(2)**q)**6 / mp.log(2))
            finite = net.quantized(False) is not None
            assert finite == (largest <= R(float(np.finfo(np.float64).max)))
            rows.append(dict(L=L,log2_n=q,max_abs_coefficient=fmt(largest),
                             all_coefficients_finite=int(finite),
                             tau=fmt(tau),bias_pair_equal=int(float(net.b[0])==float(net.b[2]))))
    save_csv("coefficient_range.csv", rows)
    return rows

coefficient_range = coefficient_sweep()
show_headers(coefficient_range,[("L",3),("max_abs_coefficient",24),
                               ("all_coefficients_finite",23),("bias_pair_equal",15)])

# %% [markdown]
# ## 3. Reduced-depth Transformer
#
# For every $j=0,\ldots,m$ retain the first $j$ update blocks and reuse the
# original two-unit output block and readout. The candidate has $j+1$ blocks
# and $20j+9$ nonzeros. The primary target is $F_n$. The CSVs also report
# deviations from the full stack. A grid pass concerns only these prefixes
# and inputs. It gives no minimum depth over other parameters or architectures.
# %%
def depth_ablation():
    summaries, points = [], []
    for q in SMALL_Q:
        small = evaluate_case(q,100)
        summaries.extend(small["depth"])
        points.extend(small["prefix_grid"])
    summaries.extend(depth_rows)
    points.extend(prefix_rows)
    save_csv("prefix_summary.csv", summaries)
    save_csv("prefix_grid.csv", points)
    by_q = defaultdict(list)
    for row in summaries:
        q = row["log2_n"]
        if q in SMALL_Q or row["digits"] == DIGITS[row["full_blocks"]]:
            by_q[q].append(row)
    selected = []
    for q, group in sorted(by_q.items()):
        m = group[0]["full_blocks"]-1
        assert [r["updates"] for r in group] == list(range(m+1))
        first = min(r["updates"] for r in group if r["fail_F"]==0)
        selected.append(dict(log2_n=q,L=m+1,updates=m,first_passing=first,
                             saved=m-first,fail_full=group[m]["fail_F"],
                             fail_drop1=group[m-1]["fail_F"], fail_drop2=group[m-2]["fail_F"],
                             fail_drop3=group[m-3]["fail_F"],fail_half=group[m//2]["fail_F"],
                             size_at_first=group[first]["size"],
                             budget_at_first_per_row=group[first]["budget_per_row"]))
    save_csv("depth.csv",selected)
    return selected

depth = depth_ablation()
show_headers(depth,[(k,len(k)) for k in ("log2_n","L","updates","first_passing","saved",
                                         "fail_drop1","fail_drop2","fail_drop3","fail_half")])


# %% [markdown]
# ### Where does reducing the depth hurt?
#
# Each cell counts the grid points whose relative error against $F_n$ exceeds
# 5%. Columns show the original depth $L$ of the Transformer. Reading a column
# downward changes only the number of update blocks.
# %%
def plot_prefixes(data):
    selected = [r for r in data if r["L"] in DIGITS]
    keys = ["fail_full","fail_drop1","fail_drop2","fail_drop3","fail_half"]
    labels = [r"$m$",r"$m-1$",r"$m-2$",r"$m-3$",r"$\lfloor m/2\rfloor$"]
    values = np.array([[int(r[key]) for r in selected] for key in keys])
    cmap = LinearSegmentedColormap.from_list("misses",
               [(0.0,"#F1F6FA"),(.22,"#B1D5E4"),(.53,"#5098B7"),(1,"#103F67")])
    fig,ax = plt.subplots(figsize=(3.42,1.82))
    fig.subplots_adjust(left=.19,right=.99,bottom=.235,top=.983)
    ax.imshow(values,cmap=cmap,vmin=0,vmax=129,aspect="auto",interpolation="nearest")
    ax.set_xticks(np.arange(5),[r["L"] for r in selected])
    ax.set_yticks(np.arange(5),labels)
    ax.tick_params(axis="both",length=0,pad=3)
    ax.set_xlabel("Original depth $L$",labelpad=2)
    ax.set_ylabel("Updates retained",labelpad=3)
    for i in np.arange(.5,4,1):
        ax.axvline(i,color="white",lw=1.6)
        ax.axhline(i,color="white",lw=1.6)
    for (i,j),value in np.ndenumerate(values):
        ax.text(j,i,str(value),ha="center",va="center",fontsize=8.2,
                color="white" if value>=78 else ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    display_figure("Reduced_Depth",fig)

plot_prefixes(depth)

# %% [markdown]
# ## Check the exported files
#
# The CSVs keep numeric strings for errors too large or too small for
# binary64. The prefix and precision grids store $\ln(1+e)$, where $e$
# is the absolute relative error. All pass decisions use unrounded values.
# We recompute counts from the individual grid records before reporting them.
# %%
def read_csv(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def check_counts(summary, raw, keys, flags):
    groups = defaultdict(list)
    key = lambda r: tuple(r[k] for k in keys)
    for row in read_csv(raw):
        groups[key(row)].append(row)
    for row in read_csv(summary):
        group = groups.pop(key(row))
        assert len(group) == int(row["points"]) == len(GRID)
        assert [int(r["i"]) for r in group] == list(range(len(GRID)))
        for flag in flags:
            assert int(row[flag]) == sum(int(r[flag]) for r in group)
    assert not groups

check_counts("prefix_summary.csv","prefix_grid.csv",["log2_n","digits","updates"],["fail_F","fail_S"])
check_counts("binary64.csv","binary64_grid.csv",["log2_n"],measures)
raw = read_csv("accuracy_grid.csv")
assert len(raw)==2*len(DIGITS)*len(GRID)
for row in read_csv("accuracy.csv"):
    selection = [r for r in raw if r["log2_n"]==row["log2_n"] and r["digits"]==row["digits"]]
    assert len(selection)==len(GRID)
    for col in ("rel_S_over_F","rel_g_over_S","rel_power_over_F"):
        assert max(R(r[col]) for r in selection)==R(row["max_"+col])
        assert not any(fail(R(r[col])) for r in selection)
for row in read_csv("costs.csv"):
    assert row == {k:str(v) for k,v in costs(int(row["L"])).items()}
for row, measured in zip(read_csv("depth.csv"),depth,strict=True):
    assert row == {k:str(v) for k,v in measured.items()}
assert len(read_csv("coefficient_range.csv"))==len(DIGITS)
print("All count, accuracy, precision and prefix checks passed.")
