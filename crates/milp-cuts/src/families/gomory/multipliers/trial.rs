//! Per-scaling-factor (`k`) exact MIR rounding, proof assembly, and cut finalization trials
//! for Gomory mixed-integer cut derivation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::{cut, cut_proof, structure};

use crate::env as separate;
use crate::exact;
use crate::families::gomory;
use crate::families::gomory::tableau as gomory_tableau;

pub(super) struct VubSlackTerm {
    pub(super) col: column::Id,
    pub(super) kind: gomory_tableau::VarBoundKind,
    pub(super) vub: structure::VubEntry,
    pub(super) signed_coeff: i128,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

pub(super) struct TrialInputs<'a> {
    pub(super) multipliers: &'a [(gomory_tableau::TableauRowOrigin, i64)],
    pub(super) activities:
        &'a BTreeMap<gomory_tableau::TableauRowOrigin, gomory_tableau::RowActivityInfo<'a>>,
    pub(super) shifted_terms: &'a [(gomory_tableau::TableauVar, i128, exact::Shift)],
    pub(super) vub_slacks: &'a [VubSlackTerm],
    pub(super) bound_sides: &'a [exact::BoundSides],
    pub(super) upper: i128,
    pub(super) divisor: i128,
    pub(super) sign: i128,
    pub(super) joined_validity: validity::Validity,
}

/// Aggregated premises with their exact multipliers.
type RowPremises = Vec<(cut_proof::RowPremise, i128)>;
type ColPremises = Vec<(cut_proof::ColumnPremise, i128)>;

/// Why one scaling factor yielded no cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrialEnd {
    /// This factor failed; the next one may still work.
    Skip,
    /// The cut is too dense, which other factors rarely improve.
    TooDense,
    /// The pass was cancelled or its frame expired.
    Stopped,
}

/// Efficacy bar a `k = ±1` cut must clear before larger scaling factors `|k| > 1` are skipped.
const STRONG_K1_EFFICACY: f64 = 1e-2;

fn should_skip_higher_k(k: i128, best_eff: Option<f64>) -> bool {
    k.abs() > 1 && best_eff.is_some_and(|eff| eff >= STRONG_K1_EFFICACY)
}

pub(super) fn search_best_k_cut(
    ctx: &gomory_tableau::GomoryContext<'_>,
    inp: TrialInputs<'_>,
    meter: &mut gomory::GomoryMeter<'_>,
) -> gomory::DeriveOutcome {
    let mut best_cut: Option<(f64, cut::Cut)> = None;
    for k in [1_i128, -1_i128, 2_i128, -2_i128, 3_i128, -3_i128] {
        // Return `Stopped` on expiry even if a weak `k = ±1` cut was found so capped runs remain a
        // strict prefix of uncapped runs.
        if ctx.env.is_cancelled() || meter.is_expired() {
            return gomory::DeriveOutcome::Stopped;
        }
        if should_skip_higher_k(k, best_cut.as_ref().map(|&(eff, _)| eff)) {
            break;
        }
        match try_factor(ctx, &inp, k, meter) {
            Ok((eff, cut)) => {
                let better = best_cut
                    .as_ref()
                    .is_none_or(|(prev_eff, _)| eff.total_cmp(prev_eff) == Ordering::Greater);
                if better {
                    best_cut = Some((eff, cut));
                }
            }
            Err(TrialEnd::Skip) => {}
            // Heuristic early stop: over-dense cuts rarely become sparse enough under other `k`.
            Err(TrialEnd::TooDense) => break,
            Err(TrialEnd::Stopped) => return gomory::DeriveOutcome::Stopped,
        }
    }

    best_cut.map_or(gomory::DeriveOutcome::NoCut, |(_, c)| {
        gomory::DeriveOutcome::Cut(Box::new(c))
    })
}

/// Rounds the row scaled by `k` and returns the resulting cut with its efficacy.
fn try_factor(
    ctx: &gomory_tableau::GomoryContext<'_>,
    inp: &TrialInputs<'_>,
    k: i128,
    meter: &mut gomory::GomoryMeter<'_>,
) -> Result<(f64, cut::Cut), TrialEnd> {
    let mut row = RoundedRow::start(ctx, inp, k).ok_or(TrialEnd::Skip)?;
    let accumulated = row.accumulate(meter);
    meter.charge(row.pending);
    accumulated?;
    poll(ctx, meter)?;
    let net = row.into_net(meter)?;
    if surely_too_dense(ctx, &net.deriv) {
        return Err(TrialEnd::TooDense);
    }
    let cut = finalize_trial(ctx, inp, net, meter)?;
    if cut.support() > ctx.limits.max_support {
        return Err(TrialEnd::TooDense);
    }
    let eff = cut.efficacy(ctx.env.relaxation.point);
    if !fits_range(ctx, &cut) || !eff.is_finite() || eff < ctx.limits.min_eff {
        return Err(TrialEnd::Skip);
    }

    Ok((eff, cut))
}

/// Whether more terms than the support limit are too large for range repair to remove.
///
/// Repair only drops coefficients more than `max_range` below the largest one, so this
/// heuristically skips rows that range repair alone cannot trim below `max_support`.
fn surely_too_dense(ctx: &gomory_tableau::GomoryContext<'_>, deriv: &exact::Derivation) -> bool {
    if deriv.len() <= ctx.limits.max_support {
        return false;
    }
    let largest = deriv.terms().map(|(_, c)| c.unsigned_abs()).max();
    let removable = largest.unwrap_or(0) / ctx.limits.max_range.max(1);

    deriv
        .terms()
        .filter(|(_, c)| c.unsigned_abs() > removable)
        .count()
        > ctx.limits.max_support
}

fn poll(
    ctx: &gomory_tableau::GomoryContext<'_>,
    meter: &mut gomory::GomoryMeter<'_>,
) -> Result<(), TrialEnd> {
    if super::check_step(ctx, meter, &mut 0) {
        return Err(TrialEnd::Stopped);
    }
    Ok(())
}

fn fits_range(ctx: &gomory_tableau::GomoryContext<'_>, cut: &cut::Cut) -> bool {
    cut.dynamism().is_some_and(|d| d <= ctx.limits.max_range)
}

/// Rounded tableau row over structural columns, accumulated term by term for one factor `k`.
struct RoundedRow<'a> {
    ctx: &'a gomory_tableau::GomoryContext<'a>,
    inp: &'a TrialInputs<'a>,
    k: i128,
    rounding: exact::MirRounding,
    rhs: i128,
    x_terms: Vec<(column::Id, i128)>,
    col_premises: ColPremises,
    /// Rows of dropped slacks, still missing their `rem_comp` factor.
    dropped_rows: RowPremises,
    /// Rows of rounded slacks, already carrying their `divisor - rem_comp` factor.
    rounded_rows: RowPremises,
    /// Total rounded multiplier of each tableau row substituted back into the cut.
    row_restored: BTreeMap<gomory_tableau::TableauRowOrigin, i128>,
    /// Terms visited since the last charge.
    pending: u64,
}

impl<'a> RoundedRow<'a> {
    /// Starts the row for `k`, or returns `None` when its fractional right-hand side is too close
    /// to an integer.
    fn start(
        ctx: &'a gomory_tableau::GomoryContext<'a>,
        inp: &'a TrialInputs<'a>,
        k: i128,
    ) -> Option<Self> {
        let k_upper = inp.upper.checked_mul(k)?;
        let rem = k_upper.rem_euclid(inp.divisor);
        if rem == 0 {
            return None;
        }
        let rem_frac = (rem as f64) / (inp.divisor as f64);
        if rem_frac < ctx.limits.away_rhs || (1.0 - rem_frac) < ctx.limits.away_rhs {
            return None;
        }
        let rounding = exact::MirRounding::new(k_upper, inp.divisor)?;
        let expanded: usize = inp.activities.values().map(|a| a.terms.len()).sum();
        let bounded = inp.shifted_terms.len();
        let substituted = inp.vub_slacks.len().saturating_mul(2);
        let capacity = expanded.saturating_add(bounded).saturating_add(substituted);

        Some(Self {
            ctx,
            inp,
            k,
            rounding,
            rhs: rounding.rhs()?,
            x_terms: Vec::with_capacity(capacity),
            col_premises: Vec::with_capacity(bounded),
            dropped_rows: Vec::with_capacity(inp.multipliers.len()),
            rounded_rows: Vec::new(),
            row_restored: BTreeMap::new(),
            pending: 0,
        })
    }

    fn accumulate(&mut self, meter: &mut gomory::GomoryMeter<'_>) -> Result<(), TrialEnd> {
        let inp = self.inp;
        for &(var, coeff, shift) in inp.shifted_terms {
            self.tick(meter)?;
            self.add_shifted(var, coeff, shift).ok_or(TrialEnd::Skip)?;
        }
        for slack in inp.vub_slacks {
            self.tick(meter)?;
            self.add_bound_slack(slack).ok_or(TrialEnd::Skip)?;
        }
        Ok(())
    }

    fn tick(&mut self, meter: &mut gomory::GomoryMeter<'_>) -> Result<(), TrialEnd> {
        self.pending = self.pending.saturating_add(1);
        if self.pending >= super::CHECK_STRIDE
            && super::check_step(self.ctx, meter, &mut self.pending)
        {
            return Err(TrialEnd::Stopped);
        }
        Ok(())
    }

    fn is_integer(&self, var: gomory_tableau::TableauVar) -> bool {
        match var {
            gomory_tableau::TableauVar::Column(col) => {
                separate::is_integer_column(self.ctx.env.model.problem, col)
            }
            gomory_tableau::TableauVar::ProblemRow(cid) => self
                .inp
                .activities
                .get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                .is_some_and(|a| a.integrality == column::Integrality::Integer),
            gomory_tableau::TableauVar::CutRow(_) => false,
        }
    }

    fn add_shifted(
        &mut self,
        var: gomory_tableau::TableauVar,
        coeff: i128,
        shift: exact::Shift,
    ) -> Option<()> {
        let scaled = coeff.checked_mul(self.k)?;
        let rounded = if self.is_integer(var) {
            self.rounding.integer_coeff(scaled)?
        } else {
            self.rounding.continuous_coeff(scaled)
        };
        if rounded == 0 {
            return self.drop_shifted(var, scaled, shift);
        }
        let (restored, constant) = shift.restore(rounded)?;
        self.rhs = self.rhs.checked_sub(constant)?;
        match var {
            gomory_tableau::TableauVar::Column(col) => {
                self.x_terms.push((col, restored));
                self.col_premises.push((shift.premise(col), rounded.abs()));
                Some(())
            }
            gomory_tableau::TableauVar::ProblemRow(cid) => {
                self.expand_row(gomory_tableau::TableauRowOrigin::Problem(cid), restored)
            }
            gomory_tableau::TableauVar::CutRow(_) if !matches!(shift, exact::Shift::Upper(_)) => {
                None
            }
            gomory_tableau::TableauVar::CutRow(rref) => {
                self.expand_row(gomory_tableau::TableauRowOrigin::Cut(rref), restored)
            }
        }
    }

    /// Records the bound that lets a term rounded to zero disappear, when only the node proves it.
    fn drop_shifted(
        &mut self,
        var: gomory_tableau::TableauVar,
        scaled: i128,
        shift: exact::Shift,
    ) -> Option<()> {
        let gomory_tableau::TableauVar::Column(col) = var else {
            return Some(());
        };
        let (side, val) = match shift {
            exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
            exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
        };
        let problem = self.ctx.env.model.problem;
        if scaled != 0 && !separate::column_bound_is_global(problem, col, side, val) {
            let weight = scaled
                .checked_abs()?
                .checked_mul(self.rounding.rem_comp())?;
            self.col_premises.push((shift.premise(col), weight));
        }
        Some(())
    }

    /// Substitutes the slack of row `origin` by its structural terms.
    fn expand_row(
        &mut self,
        origin: gomory_tableau::TableauRowOrigin,
        restored: i128,
    ) -> Option<()> {
        let act = self.inp.activities.get(&origin)?;
        let div = match origin {
            gomory_tableau::TableauRowOrigin::Problem(_) => act.divisor,
            gomory_tableau::TableauRowOrigin::Cut(_) => 1,
        };
        act.terms
            .try_for_each(|col, coeff| {
                if coeff.checked_rem(div) != Some(0) {
                    return Err(());
                }
                let quotient = coeff.checked_div(div).ok_or(())?;
                let term = restored.checked_mul(i128::from(quotient)).ok_or(())?;
                self.x_terms.push((col, term));
                Ok(())
            })
            .ok()?;
        let total = self.row_restored.entry(origin).or_insert(0);
        *total = total.checked_add(restored)?;

        Some(())
    }

    /// Rounds the continuous slack of a substituted variable bound.
    fn add_bound_slack(&mut self, slack: &VubSlackTerm) -> Option<()> {
        let scaled = match slack.kind {
            gomory_tableau::VarBoundKind::Vub => {
                slack.signed_coeff.checked_neg()?.checked_mul(self.k)?
            }
            gomory_tableau::VarBoundKind::Vlb => slack.signed_coeff.checked_mul(self.k)?,
        };
        let weight = slack.signed_coeff.checked_mul(self.k)?.checked_abs()?;
        let rem_comp = self.rounding.rem_comp();
        let rounded = self.rounding.continuous_coeff(scaled);
        if rounded == 0 {
            for &(premise, w) in &slack.row_premises {
                self.dropped_rows.push((premise, weight.checked_mul(w)?));
            }
            for &(premise, w) in &slack.col_premises {
                let scaled_weight = weight.checked_mul(w)?.checked_mul(rem_comp)?;
                self.col_premises.push((premise, scaled_weight));
            }
            return Some(());
        }

        let row_weight = self
            .inp
            .divisor
            .checked_sub(rem_comp)?
            .checked_mul(weight)?;
        for &(premise, w) in &slack.row_premises {
            self.rounded_rows
                .push((premise, row_weight.checked_mul(w)?));
        }
        let binary_coeff = rounded.checked_mul(slack.vub.factor)?;
        let constant = rounded.checked_mul(slack.vub.offset)?;
        let (x_coeff, y_coeff) = match slack.kind {
            gomory_tableau::VarBoundKind::Vub => {
                self.rhs = self.rhs.checked_sub(constant)?;
                (rounded.checked_neg()?, binary_coeff)
            }
            gomory_tableau::VarBoundKind::Vlb => {
                self.rhs = self.rhs.checked_add(constant)?;
                (rounded, binary_coeff.checked_neg()?)
            }
        };
        self.x_terms.push((slack.col, x_coeff));
        self.x_terms.push((slack.vub.binary, y_coeff));

        Some(())
    }

    /// Nets the row premises and merges the terms into a canonical inequality.
    fn into_net(mut self, meter: &mut gomory::GomoryMeter<'_>) -> Result<NetRow, TrialEnd> {
        let rem_comp = self.rounding.rem_comp();
        let mut rows = self.dropped_rows;
        if rem_comp > 1 {
            for (_, w) in &mut rows {
                *w = w.checked_mul(rem_comp).ok_or(TrialEnd::Skip)?;
            }
        }
        // Rounded slack rows already carry their `(divisor - rem_comp)` factor, so append them
        // after scaling the dropped-slack row premises by `rem_comp`.
        rows.extend(self.rounded_rows);
        gomory_tableau::push_net_row_premises(
            self.inp.activities,
            self.inp.multipliers,
            &self.row_restored,
            gomory_tableau::RowPremiseScale {
                sign: self.inp.sign,
                k: self.k,
                rem_comp,
                divisor: self.inp.divisor,
            },
            &mut rows,
        )
        .ok_or(TrialEnd::Skip)?;

        // Slack-row expansion plus the sort-merge canonicalisation, and the premise lists that
        // are built here and copied into the proof.
        meter.charge(
            exact::merge_ops(self.x_terms.len()).saturating_add(util::sat_u64(
                rows.len().saturating_add(self.col_premises.len()),
            )),
        );
        poll(self.ctx, meter)?;
        // Both branches keep denominator `divisor`: `unscale_rem_comp` either divides all four
        // arrays (`x_terms`, `rhs`, `col_premises`, `rows`) by `rem_comp` together or leaves all
        // four scaled by `rem_comp`.
        gomory_tableau::unscale_rem_comp(
            &mut self.x_terms,
            &mut self.rhs,
            &mut self.col_premises,
            &mut rows,
            rem_comp,
        );
        let deriv = exact::Derivation::raw_exact(self.x_terms, self.rhs).ok_or(TrialEnd::Skip)?;
        meter.charge(util::sat_u64(deriv.len()));
        poll(self.ctx, meter)?;

        Ok(NetRow {
            deriv,
            rows,
            cols: self.col_premises,
        })
    }
}

/// Canonical rounded inequality with the premises that prove it over the trial divisor.
struct NetRow {
    deriv: exact::Derivation,
    rows: RowPremises,
    cols: ColPremises,
}

/// Emits `net` as a cut, relaxing its coefficients when they exceed the dynamism limit.
fn finalize_trial(
    ctx: &gomory_tableau::GomoryContext<'_>,
    inp: &TrialInputs<'_>,
    net: NetRow,
    meter: &mut gomory::GomoryMeter<'_>,
) -> Result<cut::Cut, TrialEnd> {
    let NetRow { deriv, rows, cols } = net;
    let round_mode = if deriv.all_integer(ctx.env.model.problem) {
        Some(cut_proof::RoundMode::IntegerRounded)
    } else {
        (inp.divisor == 1).then_some(cut_proof::RoundMode::Exact)
    };
    if ctx.env.is_certified_vipr() && round_mode.is_none() {
        return Err(TrialEnd::Skip);
    }
    let guard = ctx.env.scope.guard(inp.joined_validity);
    let proof = match round_mode {
        Some(mode) => cut_proof::CutProof::combined(
            guard,
            cut_proof::CombinedProof::new(rows, cols, inp.divisor, mode),
        ),
        None => cut_proof::CutProof::uncertified(guard),
    };
    let mut found = separate::finalize_cut_with_fallback(
        &deriv,
        cut::SeparatorSlot::Gomory,
        ctx.env,
        separate::BaseSlices::default(),
        proof.clone(),
    );
    if found.as_ref().is_some_and(|c| !fits_range(ctx, c)) {
        let mut repair_work = 0_u64;
        let repaired = match proof.as_combined() {
            Some(combined) => separate::finalize_repaired(
                &deriv,
                cut::SeparatorSlot::Gomory,
                ctx.env,
                separate::RepairContext {
                    bound_sides: inp.bound_sides,
                    bases: separate::BaseSlices::default(),
                    max_dynamism: ctx.limits.max_range,
                    validity: inp.joined_validity,
                    row_premises: combined.rows.clone(),
                    col_premises: combined.columns.clone(),
                    divisor: combined.divisor,
                    round_mode: combined.round,
                },
                &mut repair_work,
            ),
            None => separate::finalize_repaired_uncertified(
                &deriv,
                cut::SeparatorSlot::Gomory,
                ctx.env,
                inp.bound_sides,
                ctx.limits.max_range,
                inp.joined_validity,
                &mut repair_work,
            ),
        };
        meter.charge(repair_work);
        found = repaired.or(found);
        poll(ctx, meter)?;
    }
    if found.as_ref().is_none_or(|c| !fits_range(ctx, c)) {
        meter.charge(util::sat_u64(deriv.len()));
        poll(ctx, meter)?;
        found = separate::finalize_cut_bounded_dynamism_with_fallback(
            &deriv,
            cut::SeparatorSlot::Gomory,
            ctx.env,
            separate::BaseSlices::default(),
            proof,
            ctx.limits.max_range,
        );
    }

    found.ok_or(TrialEnd::Skip)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{column, objective};
    use milp_model::kernel::structure;

    use crate::env as separate;
    use crate::exact;
    use crate::families::gomory::tableau as gomory_tableau;

    #[test]
    fn only_terms_that_repair_cannot_remove_count_as_dense() {
        let prob = milp_testkit::test_model! {
            vars: { x0: int(0, 9), x1: int(0, 9), x2: int(0, 9) },
            rows: [[(x0, 1), (x1, 1), (x2, 1)] <= 9],
            obj: max [(x0, 1)],
        };
        let st = structure::Structure::new();
        let sides = exact::read_col_bound_sides(&prob);
        let rows = exact::read_row_bound_sides(&prob);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&sides, &rows, &[0.5; 3]),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let is_dense = |coeffs: [i128; 3], max_support: usize| {
            let ctx = gomory_tableau::GomoryContext {
                env: &env,
                statuses: gomory_tableau::TableauStatuses {
                    active_cuts: &std::collections::BTreeMap::new(),
                    col_statuses: &[],
                    row_statuses: &[],
                },
                limits: gomory_tableau::GomoryLimits {
                    away_rhs: 0.01,
                    min_eff: 0.0,
                    max_support,
                    max_range: 100,
                },
            };
            let terms = (0_u32..).map(column::Id::new).zip(coeffs).collect();
            let deriv = exact::Derivation::raw_exact(terms, 9).expect("row");
            let dense = super::surely_too_dense(&ctx, &deriv);
            if dense {
                // What the check rejects, repair must indeed leave over the limit.
                let left = deriv
                    .relax_tiny_terms(&sides, ctx.limits.max_range)
                    .map_or(deriv.len(), |(repaired, _)| repaired.len());
                assert!(left > max_support, "{coeffs:?}");
            }
            dense
        };

        assert!(is_dense([1_000, 900, -800], 2));
        assert!(!is_dense([1_000, 900, -800], 3));
        // Repair drops the coefficient 3, so this row may still end within the limit.
        assert!(!is_dense([1_000, 900, 3], 2));
        assert!(is_dense([1_000, 900, 3], 1));
    }

    #[test]
    fn higher_k_factors_are_skipped_only_after_strong_unit_cut() {
        assert!(!super::should_skip_higher_k(1, Some(1.0)));
        assert!(!super::should_skip_higher_k(-1, Some(1.0)));
        assert!(!super::should_skip_higher_k(2, None));
        assert!(!super::should_skip_higher_k(2, Some(1e-4)));
        assert!(!super::should_skip_higher_k(-3, Some(9.9e-3)));
        assert!(super::should_skip_higher_k(2, Some(1e-2)));
        assert!(super::should_skip_higher_k(-3, Some(0.25)));
    }
}
