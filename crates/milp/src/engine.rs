//! Internal solver engine organized as a strictly downward layered DAG.
//!
//! Every module under `engine` may depend only on foundation crates (`milp-exact`,
//! `milp-core`, `milp-simplex`, and optionally `milp-format`) and on strictly
//! lower-ranked engine layers (`policy(0) <- lp(1) <- domain(2) <- {presolve, cuts,
//! sym, heur, cert}(3) <- search(4) <- api(5)`). Rank-3 sibling modules do not
//! import one another laterally; cross-subsystem coordination flows through
//! `domain` or `search`.
//!
//! | Layer | Module     | Primary Responsibility |
//! | ----- | ---------- | ---------------------- |
//! | 0     | `policy`   | Determinism, work-unit schedules, pacing, and telemetry |
//! | 1     | `lp`       | Exact-certified LP relaxation adapter over `milp-simplex` |
//! | 2     | `domain`   | Exact bound propagation, reversible trail, and conflict graph |
//! | 3     | `presolve` | Proof-emitting presolve reductions and exact postsolve journal |
//! | 3     | `cuts`     | Cut separation, exact verification, scoring, and cut pool |
//! | 3     | `sym`      | Exact automorphism detection, orbits, and symmetry breaking |
//! | 3     | `heur`     | Deterministic primal heuristics and LNS sub-problem schedules |
//! | 3     | `cert`     | Unified exact certificate DAG and VIPR 1.0 proof emission |
//! | 4     | `search`   | Branch-and-cut coordinator, branching, conflict learning, parallel epochs |

mod cert;
mod cuts;
mod domain;
mod heur;
mod lp;
mod policy;
mod presolve;
mod search;
mod sym;
