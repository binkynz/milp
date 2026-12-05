# milp-core

Internal workspace crate of `milp`; depend on `milp` directly.

Provides the canonical exact integer-data MIP problem representation (`model`), pure backend-free
domain bounds and row origin identifiers (`domain`, `row_origin`), worker-local deterministic
work clocks and bounded thread-pool execution (`clock`, `exec`), unscaled exact-decimal IR
(`raw`), exact rational scaling and lossless rescaling (`scale`), independent rational verification
(`check`), warm-started node LP management and exact activity propagation (`lp`), exact primal
presolve with postsolve (`presolve`), exact cutting-plane separation (`cut`), and rational
continuous completion (`completion`).
