# milp-search

Internal workspace crate of `milp`; depend on `milp` directly.

Provides deterministic primal heuristics, feasibility jump, shift-and-propagate, breakout
repair, and RENS/RINS neighbourhoods, exact best-bound branch-and-cut search with
reliability branching, 5-strategy LP-guided diving, feasibility pump, holdout, and conflict
learning, lexicographic orchestration, unified settings, and exact VIPR proof certificates.
Enable the optional `serde` feature for JSON settings, report documents, and replay bundles.
