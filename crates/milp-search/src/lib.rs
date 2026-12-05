//! Deterministic primal heuristics, exact branch-and-cut search, lexicographic orchestration,
//! and exact VIPR proof certificates for `milp`.
//!
//! Every module in this crate is strictly prefix-deterministic: floating-point relaxations and
//! scores only steer search and heuristic ordering, while exact integer/rational arithmetic
//! decides feasibility, bounds, pruning, cuts, and solution acceptance.
//!
//! # Modules
//!
//! - [`tree`]: single-level exact best-bound branch-and-cut [`tree::Search`], open node
//!   [`tree::Tree`], root opening, 5-strategy LP-guided diving, feasibility pump, holdout,
//!   propagation, and search settings.
//! - [`node`]: search node representations, reversible bound paths, and warm-start metadata.
//! - [`branch`]: reliability branching, pseudocost tables, and strong-branching probes.
//! - [`conflict`]: exact conflict-clause learning, 1-UIP resolution, and watched-literal
//!   propagation.
//! - [`effort`]: prefix-deterministic adaptive strong branching and work-driven heuristic effort
//!   control ([`effort::EffortController`]).
//! - [`heur`]: deterministic primal heuristics ([`heur::Heuristic`]), feasibility jump,
//!   shift-and-propagate, breakout repair, RENS/RINS neighbourhoods, exact completion, and
//!   candidate evaluation.
//! - [`lex`]: multi-level lexicographic [`lex::session::Session`], component cases, level value
//!   combination, records, and progress observers.
//! - [`member`]: portfolio members and pre-/post-member passes wrapping branch-and-cut search and
//!   primal heuristics.
//! - [`portfolio`]: sequential work-sliced portfolio runner, method kinds, weighted schedules, and
//!   calibrated portfolio presets.
//! - [`formation`]: shared problem formation pipeline, column-stage presolve, and layered domains.
//! - [`state`]: shared level state coordinating incumbents, bounds, holds, and fixings across
//!   members.
//! - [`ledger`]: deterministic run ledgers, heuristic/dual counters, and timing summaries.
//! - [`certificate`]: exact VIPR 1.0 proof assembly, held-level replay, and multi-level manifest
//!   writing.
//! - [`refute`]: refuting LP solver for proving single-level infeasibility.
//! - [`unbounded`]: exact primal ray search for proving unboundedness.
//! - [`settings`]: unified [`settings::Settings`] (`default`, `without_heuristics`, `certifiable`,
//!   `certified`) and optional `serde`-gated JSON serialization.
//! - [`report`]: structured solve reports and human-readable formatting.
#![cfg_attr(
    feature = "serde",
    doc = "- [`bundle`] (feature `serde`): deterministic checksummed replay bundles."
)]
#![cfg_attr(
    not(feature = "serde"),
    doc = "- `bundle` (feature `serde`): deterministic checksummed replay bundles."
)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod branch;
#[cfg(feature = "serde")]
#[cfg_attr(docsrs, doc(cfg(feature = "serde")))]
pub mod bundle;
pub mod certificate;
pub mod conflict;
pub mod effort;
pub mod formation;
pub mod heur;
pub mod ledger;
pub mod lex;
pub mod member;
pub mod node;
pub mod portfolio;
pub mod refute;
pub mod report;
pub mod settings;
pub mod state;
pub mod tree;
pub mod unbounded;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
