# Can We Efficiently Audit Transformers?

Numerical experiments for *Can We Efficiently Audit Transformers? Exponential Lower Bounds for Circuit Extraction from LLMs* by Anastasis Kratsios.

The paper constructs small Swish Transformers that any hybrid Boolean–semialgebraic circuit needs exponentially more gates to match at 5% uniform relative error. The code here does two things.

1. **`circuits/`** evaluates the construction itself. It computes the operation counts, checks the accuracy in up to 2,610 decimal digits, separates the effects of binary64 rounding, and removes Newton updates one at a time. There is no training or randomness.
2. **`surrogates/`** fits seven models of matched size (ReLU and Swish MLPs, KAN, polynomial, rational, spline, XGBoost) to $(1-p)^K$ and counts the test points where the relative error exceeds 5%. There are 840 fits, and all are saved.

![Percentage of test points above 5% relative error as K grows](surrogates/results/Surrogate_Errors.png)

## Quick start

Python 3.12 on x86-64 Linux, CPU only. No data is downloaded.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./reproduce.sh             # about 1 minute
./reproduce.sh --retrain   # also refits all 840 models, about 8 CPU-minutes more
```

To compare the paper's numbers with the recorded CSV files without rerunning anything, use `python check_paper.py`. It needs only the standard library and works on any machine.

`surrogates/` needs 80-bit extended precision because the smallest target is $2^{-4096}$. It does not run natively on Apple silicon or Windows. `circuits/` needs only NumPy, mpmath and Matplotlib and has no such restriction.

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Figure 2, costs of the two constructions | `surrogates/results.py` | `surrogates/results/Construction_Costs.pdf` |
| Figure 3, miss rates | `surrogates/results.py` | `surrogates/results/Surrogate_Errors.pdf` |
| Figure 4, pointwise error at K = 128 | `surrogates/results.py` | `surrogates/results/Pointwise_128.pdf` |
| Figure 9, reduced depth | `circuits/Transformer_Circuits.py` | `circuits/results/Reduced_Depth.pdf` |
| Figure 10, RMSE | `surrogates/results.py` | `surrogates/results/Surrogate_RMSE.pdf` |
| Table 2, miss rates | `surrogates/results.py` | `surrogates/results/miss_pct.tex`, `table.csv` |
| Table 3, binary64 | `circuits/Transformer_Circuits.py` | `circuits/results/binary64.csv` |
| Appendix B.1, cost thresholds | `circuits/Transformer_Circuits.py` | `circuits/results/costs.csv` |
| Appendix B.2, grid accuracy | `circuits/Transformer_Circuits.py` | `circuits/results/accuracy.csv` |
| Appendix B.4, reduced depth | `circuits/Transformer_Circuits.py` | `circuits/results/depth.csv`, `prefix_summary.csv` |
| Appendix B.5, fitted models | `surrogates/teacher.py`, `fit.py`, `verify.py` | `surrogates/data/` |

Figures 1 and 5–8 are diagrams.

## Layout

```
circuits/
  Transformer_Circuits.py      the full analysis, with the same cells as the notebook
  Transformer_Circuits.ipynb   the notebook with its outputs
  results/                     CSV files and plots
surrogates/
  teacher.py                   targets (1-p)^K and the constructed Transformer at 256 and 384 bits
  fit.py                       trains the seven models over 12 exponents and 10 seeds
  verify.py                    reloads and rescores every saved fit
  results.py                   plots and tables
  Surrogate_Study_4096.ipynb   runs verify.py and results.py and shows the results
  data/                        targets, fitted coefficients and scores
  results/                     summary tables and plots
  README.md                    design, seeds, precision and column definitions
check_paper.py                 compares the paper's numbers with the CSV files
reproduce.sh                   runs everything
```

## Reproducibility across machines

With the pinned packages on a CPU with AVX-512, retraining gives exactly the saved coefficients for all 840 fits. On other x86-64 CPUs, OpenBLAS sums in a different order. In a full retrain with its Haswell kernel, 7 of the 84 fitted entries of Table 2 changed, by at most 0.37 percentage points, and still no fit with K ≥ 128 passed the grid. After such a retrain, `check_paper.py` flags three polynomial numbers.

The numbers in some error columns are too large or too small for binary64. Read those columns as strings, `decimal.Decimal` or `numpy.longdouble`.

## Citation

```bibtex
@misc{kratsios2026audit,
  title  = {Can We Efficiently Audit Transformers? Exponential Lower Bounds for Circuit Extraction from {LLMs}},
  author = {Kratsios, Anastasis},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/AnastasisKratsios/Transformer_v_classical_algo}
}
```
