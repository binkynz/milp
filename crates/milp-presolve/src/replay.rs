//! Replay verification and dependency proof chain extraction for presolve records.
//!
//! Replays chronological reduction records and contradiction witnesses against a
//! fresh copy of the original [`problem::Problem`] and extracts the minimal causal
//! record chain (`dependency`) touching any contradiction or bound witness. See
//! [`verify_replay`] for which record variants are independently certified versus
//! syntactically and domain-checked without embedded proof witnesses.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

mod cardinality;
mod contradiction;
mod indicator;
pub(super) mod ops;
mod pass_cliques;
mod steps;

use milp_core::{clock, problem};
use milp_model::policy;

pub use self::ops::extract_dependency;
use super::{record, working};

/// Configuration options governing replay verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayConfig {
    /// Optional numeric Big-M conditioning cap applied when running indicator six-phase
    /// shadow synchronization during contradiction confirmation (`None` disables shadow
    /// materialization).
    pub big_m_limit: Option<u64>,
}

impl ReplayConfig {
    /// Returns a configuration with an explicit optional Big-M conditioning cap.
    #[must_use]
    pub const fn with_big_m_limit(mut self, big_m_limit: Option<u64>) -> Self {
        self.big_m_limit = big_m_limit;
        self
    }
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            big_m_limit: Some(policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get()),
        }
    }
}

/// Exact replay verification failure diagnostic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReplayError {
    /// Failed initializing exact verification model from original problem.
    #[error("replay workspace setup failed: {0}")]
    Setup(#[from] record::PresolveError),
    /// Recorded fixing or bound tightening violated existing domain box.
    #[error("record {index} produced an inconsistent domain box on column {column}")]
    InconsistentBound {
        /// Zero-based record index.
        index: usize,
        /// Column slot.
        column: u32,
    },
    /// Recorded reduction could not be validated against workspace state.
    #[error("record {index} could not be replayed against current workspace state")]
    InvalidRecord {
        /// Zero-based record index.
        index: usize,
    },
    /// Contradiction witness could not be confirmed after replaying preceding records.
    #[error("contradiction witness {0:?} not confirmed by replay")]
    UnconfirmedContradiction(record::Contradiction),
}

/// Summary report emitted after independently replaying a presolve log or contradiction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Total records replayed cleanly.
    pub records_checked: usize,
    /// Minimal causal dependency record indices reaching a witness (if queried).
    pub minimal_dependency: Vec<usize>,
    /// True if a supplied contradiction witness was independently confirmed.
    pub contradiction_confirmed: bool,
}

impl ReplayReport {
    /// Report of a replay that ends at record `idx`, which proves contradiction `c`.
    fn confirmed(records: &[record::Record], idx: usize, c: &record::Contradiction) -> Self {
        let records_checked = idx.saturating_add(1);
        Self {
            records_checked,
            minimal_dependency: extract_dependency(records, records_checked, c),
            contradiction_confirmed: true,
        }
    }
}

/// Replays every record in `records` against a fresh working copy of `orig_problem`,
/// and confirms `contradiction` when supplied.
///
/// # Trust boundary
///
/// The following records are independently verified against the current working state:
/// `RowScaled`, `CoefficientTightened`, `ColumnsMerged`, `Substituted`,
/// `ScaledSubstituted`, `SlackFolded`, `BoundSubstituted`, `RowMerged`,
/// `SyntheticSubstituted`, `SyntheticRowMerged`, `ImpliedInteger`, `IndicatorReduced`,
/// `CardinalityReduced`, `ShadowMaterialized`, `RowFolded`, `RowSideDropped`, and
/// `SyntheticRowChanged` other than a removal.
///
/// Because the remaining `Record` variants do not carry embedded proof certificates in
/// the current record format, they are only syntactically and domain-checked (trusted
/// to have been produced soundly by presolve):
/// - `ColumnFixed`: checks column slot and `Bounds::admits(value)` (ignores `fixing`/`witness`).
/// - `BoundTightened`: checks non-empty admitted interval `lower <= upper` (ignores `fixing`).
/// - `ColumnDominated`: delegates to `ColumnFixed` without a dominator witness.
/// - `RowRemoved` and synthetic row removals: retires the row without re-proving tautology or clique subsumption.
/// - `BinaryEquivalent`: checks two live distinct binary columns without re-proving equivalence.
/// - `ProbingAggregated`: checks binary representative, admitted bounds/delta, and open-guard
///   substitution without re-proving that `binary = 0/1` implies `at_zero/at_one`.
pub fn verify_replay(
    orig_problem: &problem::Problem,
    records: &[record::Record],
    contradiction: Option<&record::Contradiction>,
    clock: &mut clock::DetClock,
) -> Result<ReplayReport, ReplayError> {
    verify_replay_with_config(
        orig_problem,
        records,
        contradiction,
        ReplayConfig::default(),
        clock,
    )
}

/// Replays every record in `records` against a fresh working copy of `orig_problem`
/// under explicit [`ReplayConfig`] settings, and confirms `contradiction` when supplied.
///
/// See [`verify_replay`] for the exact trust boundary of each [`record::Record`] variant.
pub fn verify_replay_with_config(
    orig_problem: &problem::Problem,
    records: &[record::Record],
    contradiction: Option<&record::Contradiction>,
    config: ReplayConfig,
    clock: &mut clock::DetClock,
) -> Result<ReplayReport, ReplayError> {
    // Run replay on an unframed clock preserving worker/weights so an expired outer
    // frame cannot silently turn a valid record into a false ReplayError::InvalidRecord.
    let mut local_clock = clock::DetClock::new(clock.worker(), clock.weights());
    let res = verify_replay_with_config_inner(
        orig_problem,
        records,
        contradiction,
        config,
        &mut local_clock,
    );
    clock.charge_sub_ticks(local_clock.spent_sub_ticks());
    res
}

fn verify_replay_with_config_inner(
    orig_problem: &problem::Problem,
    records: &[record::Record],
    contradiction: Option<&record::Contradiction>,
    config: ReplayConfig,
    clock: &mut clock::DetClock,
) -> Result<ReplayReport, ReplayError> {
    let mut replayer = Replayer {
        ws: working::Working::from_problem(orig_problem, None, clock)?,
        orig_problem,
        records,
        contradiction,
        trigger_fixing: None,
        pass_cliques: pass_cliques::PassCliques::Outside,
    };
    let clique_start_idx = match contradiction {
        None | Some(record::Contradiction::Cardinality { .. }) => None,
        Some(_) => records
            .iter()
            .rposition(|rec| matches!(rec, record::Record::CliquePassStarted)),
    };
    let mut clique_start = None;
    for (idx, rec) in records.iter().enumerate() {
        clock.record(clock::CounterFamily::Scan, 1);
        if clique_start_idx == Some(idx) {
            clique_start = Some(contradiction::CliquePassStart::capture(&replayer.ws));
        }
        if let Some(report) = replayer.step(idx, rec, clock)? {
            return Ok(report);
        }
    }

    let mut minimal_dependency = Vec::new();
    if let Some(c) = contradiction {
        let ws = &mut replayer.ws;
        // `confirm_contradiction` reduces `ws` further, so the pass start is tried first.
        let confirmed = clique_start.is_some_and(|start| start.confirm(ws, c, clock))
            || contradiction::confirm_contradiction(ws, orig_problem, c, config.big_m_limit, clock);
        if !confirmed {
            return Err(ReplayError::UnconfirmedContradiction(c.clone()));
        }
        minimal_dependency = extract_dependency(records, records.len(), c);
    }

    Ok(ReplayReport {
        records_checked: records.len(),
        minimal_dependency,
        contradiction_confirmed: contradiction.is_some(),
    })
}

/// Working copy of the original problem that records are replayed on.
struct Replayer<'a> {
    ws: working::Working,
    orig_problem: &'a problem::Problem,
    records: &'a [record::Record],
    contradiction: Option<&'a record::Contradiction>,
    /// Trigger column and indicator of the preceding record, when it fixed that trigger.
    trigger_fixing: Option<(u32, problem::constraint::Id)>,
    pass_cliques: pass_cliques::PassCliques,
}

impl Replayer<'_> {
    /// Replays record `idx`; a report ends the replay at the witnessed contradiction.
    fn step(
        &mut self,
        idx: usize,
        rec: &record::Record,
        clock: &mut clock::DetClock,
    ) -> Result<Option<ReplayReport>, ReplayError> {
        let outside = pass_cliques::PassCliques::Outside;
        self.pass_cliques =
            std::mem::replace(&mut self.pass_cliques, outside).advance(rec, &self.ws, clock);
        let trigger_fixing = self.trigger_fixing.take();
        let (records, contradiction) = (self.records, self.contradiction);
        match *rec {
            record::Record::ColumnFixed {
                column,
                value,
                fixing,
                witness,
            } => {
                let report = self.fix_column(column, value, (fixing, witness), idx)?;
                if fixing == record::Fixing::IndicatorOrCardinality
                    && let Some(w) = witness
                    && let Ok(slot) = u32::try_from(column.slot())
                {
                    self.trigger_fixing = Some((slot, w));
                }
                Ok(report)
            }
            record::Record::ColumnDominated { column, value } => {
                self.fix_column(column, value, (record::Fixing::Dual, None), idx)
            }
            record::Record::BoundTightened {
                column,
                lower,
                upper,
                fixing,
            } => steps::replay_bound_tightened_step(
                &mut self.ws,
                (column, lower, upper, fixing),
                records,
                idx,
                contradiction,
            ),
            record::Record::ProbingAggregated {
                column,
                binary,
                at_zero,
                at_one,
            } => steps::replay_probing_aggregated_step(
                &mut self.ws,
                (column, binary, at_zero, at_one),
                records,
                idx,
                contradiction,
                clock,
            ),
            record::Record::RowMerged { into, absorbed } => self.merge_rows(
                record::RowRef::Original(into),
                record::RowRef::Original(absorbed),
                idx,
            ),
            record::Record::SyntheticRowMerged { into, absorbed } => {
                self.merge_rows(into, absorbed, idx)
            }
            record::Record::CardinalityReduced { constraint } => {
                cardinality::replay_cardinality_reduced_step(
                    &mut self.ws,
                    constraint,
                    records,
                    idx,
                    contradiction,
                )
            }
            record::Record::IndicatorReduced { constraint } => {
                indicator::replay_indicator_reduced_step(
                    &mut self.ws,
                    self.orig_problem,
                    constraint,
                    trigger_fixing,
                    idx,
                    clock,
                )?;
                Ok(None)
            }
            _ => {
                self.rewrite(idx, rec, clock)?;
                Ok(None)
            }
        }
    }

    fn fix_column(
        &mut self,
        column: problem::column::Id,
        value: i64,
        reason: (record::Fixing, Option<problem::constraint::Id>),
        idx: usize,
    ) -> Result<Option<ReplayReport>, ReplayError> {
        let (records, contradiction) = (self.records, self.contradiction);
        let ws = &mut self.ws;
        steps::replay_fix_column_step(ws, column, value, reason, records, idx, contradiction)
    }

    fn merge_rows(
        &mut self,
        into: record::RowRef,
        absorbed: record::RowRef,
        idx: usize,
    ) -> Result<Option<ReplayReport>, ReplayError> {
        let kept = self.row_index(into, idx)?;
        let dropped = self.row_index(absorbed, idx)?;
        if kept == dropped {
            return Err(ReplayError::InvalidRecord { index: idx });
        }
        ops::replay_row_merged_step(
            &mut self.ws,
            (kept, dropped),
            (into, absorbed),
            self.records,
            idx,
            self.contradiction,
        )
    }

    fn row_index(&self, row: record::RowRef, idx: usize) -> Result<usize, ReplayError> {
        steps::resolve_row_ref(&self.ws, row).ok_or(ReplayError::InvalidRecord { index: idx })
    }

    /// Replays a record that can prove no contradiction by itself.
    fn rewrite(
        &mut self,
        idx: usize,
        rec: &record::Record,
        clock: &mut clock::DetClock,
    ) -> Result<(), ReplayError> {
        let invalid = ReplayError::InvalidRecord { index: idx };
        let cliques = self.pass_cliques.cliques();
        let ws = &mut self.ws;
        match *rec {
            record::Record::CliquePassStarted => Ok(()),
            record::Record::RowScaled { row, gcd } => {
                ops::coeff::replay_row_scaled_step(ws, row, gcd, idx)
            }
            record::Record::CoefficientTightened { row, column, coeff } => {
                steps::replay_coefficient_tightened_step(
                    ws, row, column, coeff, cliques, idx, clock,
                )
            }
            record::Record::ColumnsMerged { into, absorbed } => {
                ops::merge::replay_columns_merged(ws, into, absorbed, idx)
            }
            record::Record::Substituted { column, row } => {
                ops::replay_equality_substitution(ws, column, row, Some(1), clock, idx)
            }
            record::Record::ScaledSubstituted { column, row, denom } if denom > 1 => {
                ops::replay_equality_substitution(ws, column, row, Some(denom), clock, idx)
            }
            record::Record::SlackFolded { column, row } => {
                ops::replay_slack_fold(ws, column, row, clock, idx)
            }
            record::Record::BoundSubstituted { column, row } => {
                ops::replay_bound_substituted(ws, column, row, clock, idx)
            }
            record::Record::RowRemoved { row } => {
                let r_idx = self.row_index(record::RowRef::Original(row), idx)?;
                if self.ws.retire_row(r_idx) {
                    Ok(())
                } else {
                    Err(invalid)
                }
            }
            record::Record::SyntheticRowChanged {
                synthetic_row,
                change,
            } => steps::replay_synthetic_row_changed_step(
                ws,
                synthetic_row,
                change,
                cliques,
                idx,
                clock,
            ),
            record::Record::RowFolded { row } => steps::replay_row_folded_step(ws, row, idx),
            record::Record::RowSideDropped {
                row,
                side,
                ref cliques,
            } => ops::side::replay_row_side_dropped(ws, row, side, cliques, idx, clock),
            record::Record::SyntheticSubstituted {
                column,
                synthetic_row,
                kind,
            } => steps::replay_synthetic_substituted_step(
                ws,
                column,
                synthetic_row,
                kind,
                idx,
                clock,
            ),
            record::Record::BinaryEquivalent {
                target,
                source,
                relation,
            } => steps::replay_binary_equivalent_step(ws, target, source, relation, idx),
            record::Record::ImpliedInteger { column } => {
                steps::replay_implied_integer_step(ws, column, idx)
            }
            record::Record::ShadowMaterialized { indicator, big_m }
                if indicator::replay_shadow_materialized(ws, indicator, big_m) =>
            {
                Ok(())
            }
            // A failed guard above, or a record `step` replays itself.
            record::Record::ScaledSubstituted { .. }
            | record::Record::ShadowMaterialized { .. }
            | record::Record::ColumnFixed { .. }
            | record::Record::ColumnDominated { .. }
            | record::Record::BoundTightened { .. }
            | record::Record::ProbingAggregated { .. }
            | record::Record::RowMerged { .. }
            | record::Record::SyntheticRowMerged { .. }
            | record::Record::CardinalityReduced { .. }
            | record::Record::IndicatorReduced { .. } => Err(invalid),
        }
    }
}

#[cfg(test)]
mod tests;
