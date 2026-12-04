# milp-simplex

Internal workspace crate of `milp`; depend on `milp` directly.

Exact-certified, deterministic bounded-variable dual simplex LP engine over integer
data. Floating point steers pricing, pivoting, and LU factorization while every dual
lower bound, reduced cost, cutoff, and Farkas infeasibility certificate is proved in
exact 384-bit / 3,584-bit arithmetic via `milp-exact` (zero arbitrary-precision
dependencies in normal builds).
