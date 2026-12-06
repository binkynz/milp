//! Per-component state, per-level configuration overrides (`LevelOptions`), opaque warm-start
//! handoffs (`BasisSnapshot` / `CrossoverSnapshot`), and `Validity`-filtered stores.

use std::sync::Arc;

use milp_core::model::{level, problem};
use milp_core::space::validity;
use milp_core::{raw, row_origin, scale};
use milp_cuts::pool;
use milp_lp::{basis, structure};

use crate::config;
use crate::lex::holds;
use crate::search::conflict;

/// Per-level configuration overrides applied when entering a specific lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelOptions {
    /// Optional deterministic work-unit limit override for this level.
    pub work_limit: Option<u64>,
    /// Optional presolve configuration override.
    pub presolve: Option<config::PresolveConfig>,
    /// Optional cutting-plane configuration override.
    pub cuts: Option<config::CutConfig>,
    /// Optional branching configuration override.
    pub branch: Option<config::BranchConfig>,
    /// Optional diving configuration override.
    pub dive: Option<config::DiveConfig>,
    /// Optional heuristic configuration override.
    pub heur: Option<config::HeurConfig>,
    /// Optional restart configuration override.
    pub restart: Option<config::RestartConfig>,
    /// Optional tree memory limit override.
    pub memory: Option<config::MemoryConfig>,
}

impl LevelOptions {
    /// Creates an empty [`LevelOptions`] inheriting all base [`config::EngineConfig`] fields.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            work_limit: None,
            presolve: None,
            cuts: None,
            branch: None,
            dive: None,
            heur: None,
            restart: None,
            memory: None,
        }
    }

    /// Sets a deterministic work-unit limit override for this level.
    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: Option<u64>) -> Self {
        self.work_limit = work_limit;
        self
    }

    /// Applies any populated overrides on top of `base`, returning the effective
    /// [`config::EngineConfig`] for this level.
    #[must_use]
    pub fn apply_to(&self, base: &config::EngineConfig) -> config::EngineConfig {
        let mut out = *base;
        if let Some(limit) = self.work_limit {
            out.work.work_limit = Some(limit);
        }
        if let Some(p) = self.presolve {
            out.presolve = p;
        }
        if let Some(c) = self.cuts {
            out.cuts = c;
        }
        if let Some(b) = self.branch {
            out.branch = b;
        }
        if let Some(d) = self.dive {
            out.dive = d;
        }
        if let Some(h) = self.heur {
            out.heur = h;
        }
        if let Some(r) = self.restart {
            out.restart = r;
        }
        if let Some(m) = self.memory {
            out.memory = m;
        }

        out
    }
}

/// One independent component problem submitted to [`crate::lex::LexOrchestrator::solve_components`].
#[non_exhaustive]
#[derive(Clone)]
pub struct ComponentInput {
    /// Canonical component MIP problem.
    pub problem: Arc<problem::MipProblem>,
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map between `problem` and `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
    /// Whether this component participates in [`holds::Combination::Max`] levels.
    pub participation: holds::Participation,
}

impl ComponentInput {
    /// Creates a [`ComponentInput`] with [`holds::Participation::Taking`] and no raw model.
    #[must_use]
    pub const fn new(problem: Arc<problem::MipProblem>) -> Self {
        Self {
            problem,
            raw_model: None,
            rescale: None,
            participation: holds::Participation::Taking,
        }
    }

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`].
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw_model = Some(raw_model);
        self.rescale = Some(rescale);
        self
    }

    /// Sets [`holds::Participation`] (`Taking` or `Idle`) for `Max`-combined levels.
    #[must_use]
    pub const fn with_participation(mut self, participation: holds::Participation) -> Self {
        self.participation = participation;
        self
    }
}

/// Opaque cross-level warm-start carrier enforcing `LexHoldAndValidity` handoff rules:
/// - `BasisSnapshot` is validity-checked and fail-closed rejected if stale or foreign.
/// - `CrossoverSnapshot` transfers unconditionally across levels.
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct WarmStartHandoff {
    /// Saved basis snapshot paired with its derived [`validity::Validity`].
    pub basis: Option<(basis::BasisSnapshot, validity::Validity)>,
    /// Saved adaptive simplex crossover selectors.
    pub crossover: Option<basis::CrossoverSnapshot>,
}

impl WarmStartHandoff {
    /// Creates an empty [`WarmStartHandoff`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            basis: None,
            crossover: None,
        }
    }

    /// Saves opaque basis and crossover snapshots after completing `at_level`.
    pub fn capture(
        &mut self,
        basis: Option<basis::BasisSnapshot>,
        basis_validity: validity::Validity,
        crossover: Option<basis::CrossoverSnapshot>,
    ) {
        self.basis = basis.map(|b| (b, basis_validity));
        if let Some(c) = crossover {
            self.crossover = Some(c);
        }
    }

    /// Returns `(valid_basis, crossover)` for entering `next_level` under `holds`, rejecting any
    /// stale or dropped `BasisSnapshot` (`NoStaleCutLeakage`) while preserving `CrossoverSnapshot`
    /// (`CrossoverSnapshotInvariant`).
    #[must_use]
    pub fn for_level(
        &self,
        holds: &holds::HoldTable,
        next_level: level::Id,
    ) -> (
        Option<basis::BasisSnapshot>,
        Option<basis::CrossoverSnapshot>,
    ) {
        let valid_basis = self.basis.as_ref().and_then(|(snap, val)| {
            holds
                .is_valid_at(*val, next_level, None)
                .then(|| snap.clone())
        });

        (valid_basis, self.crossover)
    }
}

/// Filters [`structure::Structure`] entries against `holds` for `level` (`NoStaleCutLeakage`).
#[must_use]
pub fn filter_structure(
    raw_structure: &structure::Structure,
    holds: &holds::HoldTable,
    level: level::Id,
) -> structure::Structure {
    raw_structure.filter_with(|v| holds.is_valid_at(v, level, None))
}

/// Drops any cuts in `cut_pool` whose validity is stale at `level` or invalidated by dropped holds.
pub fn filter_cut_pool(cut_pool: &mut pool::CutPool, holds: &holds::HoldTable, level: level::Id) {
    let _ = cut_pool.drop_level(level);
    let to_evict: Vec<row_origin::PoolRef> = cut_pool
        .cuts_valid_at(level, None)
        .into_iter()
        .filter_map(|(rref, cut)| {
            if holds.is_valid_at(cut.validity(), level, None) {
                None
            } else {
                rref.pool()
            }
        })
        .collect();
    for pref in to_evict {
        let _ = cut_pool.evict(pref);
    }
}

/// Drops any learned conflict clauses whose validity no longer holds at `level` or under `holds`.
pub fn filter_conflict_clauses(
    clauses: &mut conflict::ConflictClauseStore,
    holds: &holds::HoldTable,
    level: level::Id,
) {
    clauses.retain_valid_with(|v| holds.is_valid_at(v, level, None));
}
