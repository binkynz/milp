# milp-format

Internal workspace crate of `milp`; depend on `milp` directly.

Provides an exact decimal-preserving MPS reader, writer, deterministic permutation, and
`RawModel` conversion (`mps`), exact rational `.sol`, `.sol.gz`, and `.json` primal solution
codecs (`sol`), and optional VIPR 1.0 certificate serialization, SHA-256 hashing, and exact
verification behind the `vipr` feature (`vipr`).
