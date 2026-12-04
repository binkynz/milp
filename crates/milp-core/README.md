# milp-core

Internal workspace crate of `milp`; depend on `milp` directly.

Provides the canonical exact integer-data MIP problem representation, lexicographic levels,
deterministic work clock and budgeting, warm-started node LP management and exact activity
propagation (`lp`), exact primal presolve and column reductions with postsolve (`presolve`),
exact cutting-plane separators, cut pool, and conflict-row learning (`cut`), and exact
p-adic/rational continuous completion (`completion`).
