# milp-exact

Internal workspace crate of `milp`; depend on `milp` directly.

Provides zero-dependency checked 384-bit (`wide::Wide`) and 3,584-bit (`vast::Vast`)
integer arithmetic, Jebelean exact division, and exact 384-bit rational values
(`value::Value`). With the optional `bigint` feature enabled, also provides canonical
inline-or-boxed rationals (`number::Rational`), exact decimal parsing (`decimal::Decimal`),
exact rational/dyadic helpers (`rational`), p-adic Dixon linear system solving with Wang
rational reconstruction (`dixon`), and the unified Dixon-plus-Markowitz sparse linear solver
(`linear`).
