# Numerical material for the two theorems

The original single-token stack, training data, explicit circuit and figures are unchanged. The sharper direct-sum estimate changes the lower-bound column and the depth at which it exceeds the Transformer budget. The cost comparison with the particular repeated-squaring circuit still crosses at 12. The optimum first exceeds the budget at some depth between 12 and 14, inclusive.

## Quick checks with Python 3

Run from the experiments directory. Both checks use only the Python standard library.

    python check_bounds.py
    python polytest/verify_extrema.py

The first command generates crossover.csv, proves the integer rounding for depths 9–14 and verifies the two numerical inequalities for the explicit circuit with a floor of 2^(-1074). The floor is a tolerance in an exact-real calculation. The second command checks the saved degree-88 coefficients by integer root isolation and alternation. It writes alternation.csv. To regenerate the coefficients before verification, run polytest/make_poly.py with gmpy2 in a separate working copy.

## Full checks

The data were generated with Python 3.12 on x86-64 Linux. The training scripts use NumPy longdouble with the x87 exponent range. To verify the archived model fits without retraining, use a working copy and run

    python -m pip install -r requirements.txt
    python Swish_Ablations.py
    python surrogates/verify.py
    python surrogates/results.py
    python ablation/summarize.py
    python positive/certify.py

The original ablations are supplied as both a script and a notebook. Swish_CSVs.zip includes their nine reference CSVs. The fitted models, reference arrays and scripts for Figures 2–4 and 10 are under surrogates/. The ablation/ directory gives the 840 paired weighted fits and their diagnostics, including zeros introduced when storing the training labels or weights. Each subdirectory has its own instructions for retraining. These scores compare fits to powers, whereas the lower bound holds for the optimum over all admissible circuits emulating the stack.

The additional positive/ check certifies a different polynomial for K=128 with exact rational bounds. It is independent of the K=256 minimax calculation in Appendix B.6.
