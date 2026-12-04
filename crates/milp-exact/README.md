# milp-exact

Internal workspace crate of `milp`; depend on `milp` directly.

Provides zero-dependency checked 384-bit (`wide::Wide`) and 3,584-bit (`vast::Vast`)
integer arithmetic, Jebelean exact division, and exact 384-bit rational values
(`value::Value`). With the optional `bigint` feature enabled, also provides exact
decimal parsing (`decimal::Decimal`), exact rational/dyadic helpers (`rational`), and
p-adic Dixon linear system solving with Wang rational reconstruction (`dixon`).
