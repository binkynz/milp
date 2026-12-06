# milp-core

Internal workspace crate of `milp`; depend on `milp` directly.

Provides pure backend-free domain bounds, dense typed-key tables, invariant errors, and row
origin identifiers (`domain`, `index`, `invariant`, `row_origin`), worker-local deterministic
work clocks and bounded thread-pool execution (`clock`, `exec`), and (behind the `bigint`
feature) unscaled exact-decimal IR (`raw`), exact rational scaling and lossless rescaling
(`scale`), canonical exact integer-data MIP problem representation (`model`), coordinate spaces
(`space`), exact proof objects (`certificate`), and independent rational verification (`check`).
