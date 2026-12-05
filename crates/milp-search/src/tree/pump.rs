//! Root feasibility pump configuration and deterministic projection-rounding runner.
//!
//! # References
//!
//! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical Programming 104(1):91-104.
//! - Livio Bertacco, Matteo Fischetti, Andrea Lodi (2007). A feasibility pump heuristic for general mixed-integer problems. Discrete Optimization 4(1):63-76.

pub(crate) mod projection {
    //! Matrix-compact feasibility pump projection LP and objective-blending schedule.
    //!
    //! # References
    //!
    //! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical Programming 104(1):91-104.
    //! - Tobias Achterberg, Timo Berthold (2007). Improving the feasibility pump. Discrete Optimization 4(1):77-86.

    mod base {
        //! Objective-blending schedule and compact projection objective assembly for the feasibility pump.
        //!
        //! # References
        //!
        //! - Tobias Achterberg, Timo Berthold (2007). Improving the feasibility pump. Discrete Optimization 4(1):77-86.
        //! - Matteo Fischetti, Fred Glover, Andrea Lodi (2005). The feasibility pump. Mathematical Programming 104(1):91-104.

        use std::collections::BTreeMap;

        use milp_simplex::model::builder;
        use milp_simplex::{basis, coefficient, column, row, term};

        use crate::tree::pump::rounding;

        pub(super) struct Rebuilt {
            pub(super) builder: builder::Builder<builder::Pending>,
            pub(super) col_statuses: Vec<basis::Status>,
            pub(super) row_statuses: Vec<basis::Status>,
            pub(super) interior: BTreeMap<usize, Interior>,
            pub(super) interior_gaps: Vec<(usize, column::Id)>,
        }

        pub(super) struct BaseModel {
            pub(super) columns: Vec<column::Bounds>,
            pub(super) rows: Vec<(Vec<(column::Id, i64)>, row::Range)>,
            pub(super) costs: Vec<(column::Id, i64)>,
            pub(super) nonzeros: u64,
        }

        impl BaseModel {
            pub(super) fn rebuild(
                &self,
                prev_basis: &basis::Snapshot,
                prev_columns: &[column::Id],
                prev_rows: &[row::Id],
                distances: &[super::Distance],
                prev_interior: &BTreeMap<usize, Interior>,
                interior: &[(usize, i64)],
            ) -> Option<Rebuilt> {
                let mut built = builder::Builder::new();
                let mut col_statuses = Vec::with_capacity(self.columns.len() + interior.len());
                let mut row_statuses = Vec::with_capacity(self.rows.len() + interior.len() * 2);

                for (&bounds, &prev_col) in self.columns.iter().zip(prev_columns) {
                    built.column(bounds).ok()?;
                    col_statuses.push(prev_basis.status(prev_col).unwrap_or(basis::Status::Lower));
                }
                for ((row_terms, range), &prev_row) in self.rows.iter().zip(prev_rows) {
                    let built_terms = terms(row_terms.iter().copied())?;
                    built.row(built_terms, *range).ok()?;
                    row_statuses.push(
                        prev_basis
                            .row_status(prev_row)
                            .unwrap_or(basis::Status::Basic),
                    );
                }

                let mut next_interior = BTreeMap::new();
                let mut interior_gaps = Vec::with_capacity(interior.len());
                for (idx, _) in interior {
                    let distance = distances.get(*idx)?;
                    let (lower, upper) = distance.bounds();
                    let width = upper.checked_sub(lower)?;
                    let spread = column::Bounds::new(0, width).ok()?;
                    let gap = built.column(spread).ok()?;
                    let neg_upper = upper.checked_neg()?;
                    let below_terms = terms([(gap, 1), (distance.column(), -1)])?;
                    let above_terms = terms([(gap, 1), (distance.column(), 1)])?;
                    let (Ok(below), Ok(above)) = (
                        built.row(below_terms, row::Range::AtLeast(neg_upper)),
                        built.row(above_terms, row::Range::AtLeast(lower)),
                    ) else {
                        return None;
                    };
                    if let Some(old) = prev_interior.get(idx) {
                        col_statuses
                            .push(prev_basis.status(old.gap).unwrap_or(basis::Status::Lower));
                        row_statuses.push(
                            prev_basis
                                .row_status(old.rows.0)
                                .unwrap_or(basis::Status::Basic),
                        );
                        row_statuses.push(
                            prev_basis
                                .row_status(old.rows.1)
                                .unwrap_or(basis::Status::Basic),
                        );
                    } else {
                        col_statuses.push(basis::Status::Lower);
                        row_statuses.push(basis::Status::Basic);
                        row_statuses.push(basis::Status::Basic);
                    }
                    next_interior.insert(
                        *idx,
                        Interior {
                            gap,
                            rows: (below, above),
                            sides: (neg_upper, lower),
                        },
                    );
                    interior_gaps.push((*idx, gap));
                }

                Some(Rebuilt {
                    builder: built,
                    col_statuses,
                    row_statuses,
                    interior: next_interior,
                    interior_gaps,
                })
            }
            pub(super) fn objective(
                &self,
                distances: &[super::Distance],
                fade: Option<&FadeSchedule>,
                boundary: &[(usize, i8)],
                interior_gaps: &[(usize, column::Id)],
                blend: Option<(usize, u64, u64)>,
            ) -> Option<term::Terms> {
                let mut merged: BTreeMap<column::Id, i64> = BTreeMap::new();
                let mut add = |col: column::Id, delta: i64| -> Option<()> {
                    if delta == 0 {
                        return Some(());
                    }
                    let entry = merged.entry(col).or_insert(0);
                    *entry = entry.checked_add(delta)?;
                    Some(())
                };

                let dist_scale: i64 = match blend {
                    Some((_, share, kept)) => {
                        let unit = fade?.unit();
                        let ratio = share as f64 / FadeSchedule::WHOLE as f64 * unit;
                        for &(col, cost) in &self.costs {
                            let value = (ratio * cost as f64).round();
                            if !value.is_finite() || value.abs() >= 9.0e15 {
                                return None;
                            }
                            add(col, value as i64)?;
                        }
                        i64::try_from(kept).ok()?
                    }
                    None => 1,
                };

                if dist_scale != 0 {
                    for &(idx, sign) in boundary {
                        let distance = distances.get(idx)?;
                        let coeff = dist_scale
                            .checked_mul(distance.weight())?
                            .checked_mul(i64::from(sign))?;
                        add(distance.column(), coeff)?;
                    }
                    for &(idx, gap) in interior_gaps {
                        let distance = distances.get(idx)?;
                        let coeff = dist_scale.checked_mul(distance.weight())?;
                        add(gap, coeff)?;
                    }
                }

                let entries = merged
                    .into_iter()
                    .filter(|(_, value)| *value != 0)
                    .map(|(col, value)| {
                        Some((col, coefficient::Coefficient::try_from(value).ok()?))
                    })
                    .collect::<Option<Vec<_>>>()?;

                term::Terms::new(entries).ok()
            }
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) struct Interior {
            pub(super) gap: column::Id,
            pub(super) rows: (row::Id, row::Id),
            pub(super) sides: (i64, i64),
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(super) struct AimedState {
            pub(super) stage: rounding::Stage,
            pub(super) fade_round: Option<usize>,
            pub(super) boundary: Vec<(usize, i8)>,
            pub(super) interior: Vec<usize>,
        }

        // Geometric objective-blending schedule for `Mode::Objective` over the first stage.
        pub(super) struct FadeSchedule {
            unit: f64,
            rounds: Vec<(u64, u64)>,
        }

        impl FadeSchedule {
            const WHOLE: u64 = 1_000_000;
            const START: u64 = 500_000;
            const LAST: u64 = 10_000;
            const SCALE: u64 = 1_000;
            const ENTRIES: usize = 1 << 22;

            pub(super) fn new(
                distance_len: usize,
                costs: &[(column::Id, i64)],
            ) -> Option<FadeSchedule> {
                let length = costs
                    .iter()
                    .map(|(_, cost)| (*cost as f64) * (*cost as f64))
                    .sum::<f64>()
                    .sqrt();
                if length <= 0.0 || distance_len == 0 {
                    return None;
                }
                let unit = FadeSchedule::SCALE as f64 * (distance_len as f64).sqrt() / length;
                let count = (FadeSchedule::ENTRIES
                    / distance_len.saturating_add(costs.len()).max(1))
                .clamp(1, 12);
                let mut share = FadeSchedule::START;
                let mut rounds = Vec::new();
                while share >= FadeSchedule::LAST && rounds.len() < count {
                    let kept = FadeSchedule::SCALE.saturating_mul(FadeSchedule::WHOLE - share)
                        / FadeSchedule::WHOLE;
                    rounds.push((share, kept));
                    share = share.saturating_mul(7) / 10;
                }

                Some(FadeSchedule { unit, rounds })
            }

            pub(super) fn unit(&self) -> f64 {
                self.unit
            }

            pub(super) fn len(&self) -> usize {
                self.rounds.len()
            }

            pub(super) fn round(&self, index: usize) -> Option<(u64, u64)> {
                self.rounds.get(index).copied()
            }
        }

        pub(super) fn terms(
            entries: impl IntoIterator<Item = (column::Id, i64)>,
        ) -> Option<term::Terms> {
            let entries = entries
                .into_iter()
                .map(|(column, value)| {
                    Some((column, coefficient::Coefficient::try_from(value).ok()?))
                })
                .collect::<Option<Vec<_>>>()?;

            term::Terms::new(entries).ok()
        }
    }

    use std::cmp::Ordering;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use milp_core::control::{tally, work};
    use milp_core::lp::{self, accounting};
    use milp_core::model::column as core_column;
    use milp_core::space::validity;
    use milp_simplex::model::builder;
    use milp_simplex::{basis, bound, column, counter, engine, objective, outcome, row, solve};

    use crate::tree::pump::rounding;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum ContinuousCompletion {
        FeasibleComplete(Vec<i64>),
        FeasibleIntegral,
        Infeasible,
    }

    pub(crate) struct Projection {
        base: base::BaseModel,
        columns: Vec<column::Id>,
        base_rows: Vec<row::Id>,
        level: objective::Id,
        orig_level: Option<objective::Id>,
        distances: Vec<Distance>,
        has_binaries: bool,
        has_non_binary: bool,
        fade: Option<base::FadeSchedule>,
        copy: engine::Engine,
        prior_apart: tally::Apart,
        prior_corrected: tally::Corrected,
        interior: BTreeMap<usize, base::Interior>,
        aimed: Option<base::AimedState>,
    }

    impl Projection {
        // `weighted` holds each integer column's slot, LP column, distance weight, and binary flag;
        // returns `None` if the model builder refuses the copy or no weighted integer column exists.
        pub(crate) fn build(
            lp: &lp::NodeLp,
            level: objective::Id,
            weighted: &[WeightedColumn],
            blended: bool,
        ) -> Option<Projection> {
            let search = lp.engine();
            let model = search.model();
            let iterate = search.iterate();
            let mut built = builder::Builder::new();
            let mut columns = Vec::new();
            let mut base_bounds = Vec::new();
            let mut statuses = Vec::new();
            let mut own = BTreeMap::new();

            for (id, _) in lp.formulation().map().columns() {
                let held = search.bounds(bound::Target::Column(id.column()))?;
                let made = built.column(held).ok()?;
                columns.push(made);
                base_bounds.push(held);
                own.insert(id.column(), made);
                statuses.push(
                    iterate
                        .as_ref()
                        .and_then(|at| at.status(id.column()))
                        .unwrap_or(basis::Status::Lower),
                );
            }
            if columns.len() != usize::try_from(model.columns()).ok()? {
                return None;
            }

            let deactivated: BTreeSet<row::Id> = lp
                .records()
                .filter(|(at, _)| lp.is_deactivated(*at))
                .filter_map(|(_, engine_row)| lp.current(engine_row).ok())
                .collect();
            let mut base_rows = Vec::new();
            let mut base_row_ids = Vec::new();
            let mut row_statuses = Vec::new();
            let mut nonzeros = 0_u64;
            for listed in lp.formulation().rows() {
                if deactivated.contains(&listed.id())
                    || listed.validity().region() != validity::Region::Global
                {
                    continue;
                }
                let Some(held) = search.bounds(bound::Target::Row(listed.id())) else {
                    continue;
                };
                let raw_terms: Option<Vec<(column::Id, i64)>> = listed
                    .terms()
                    .iter()
                    .map(|(col, value)| Some((*own.get(&col.column())?, *value)))
                    .collect();
                let Some(raw_terms) = raw_terms else {
                    continue;
                };
                let Some(terms) = base::terms(raw_terms.iter().copied()) else {
                    continue;
                };
                let range = match held.lower() == held.upper() {
                    true => row::Range::Equal(held.lower()),
                    false => match row::Range::between(held.lower(), held.upper()) {
                        Ok(range) => range,
                        Err(_) => continue,
                    },
                };
                let Ok(made_row) = built.row(terms, range) else {
                    continue;
                };
                nonzeros = nonzeros
                    .saturating_add(u64::try_from(listed.terms().len()).unwrap_or(u64::MAX));
                base_rows.push((raw_terms, range));
                base_row_ids.push(made_row);
                row_statuses.push(
                    iterate
                        .as_ref()
                        .and_then(|at| at.row_status(listed.id()))
                        .unwrap_or(basis::Status::Basic),
                );
            }

            let limit = i128::from(column::Bounds::LIMIT);
            let mut distances = Vec::new();
            for entry in weighted.iter().copied() {
                let held = search.bounds(bound::Target::Column(entry.column))?;
                let column = *own.get(&entry.column)?;
                let width = i128::from(held.upper()) - i128::from(held.lower());
                // Auxiliary distance columns `d_j` in `[0, width]` and linking rows `d_j - x_j >= -ub`
                // / `d_j + x_j >= lb` are built unsteered, so skip columns whose `d_j` or linking
                // activities would exceed `Bounds::LIMIT` on an interior target.
                if entry.weight <= 0
                    || width <= 0
                    || width > limit
                    || width - i128::from(held.lower()) > limit
                    || width + i128::from(held.upper()) > limit
                {
                    continue;
                }
                distances.push(Distance::new(
                    entry.slot,
                    column,
                    (held.lower(), held.upper()),
                    (entry.weight, entry.binary),
                ));
            }
            if distances.is_empty() {
                return None;
            }

            let costs: Vec<(column::Id, i64)> = model
                .costs(level)?
                .filter_map(|(column, cost)| Some((*own.get(&column)?, cost)))
                .collect();
            let objective_terms = base::terms(costs.iter().copied())?;
            let orig_terms = base::terms(costs.iter().copied());
            let (built, ids) = match orig_terms {
                Some(orig) => built.objectives([objective_terms, orig]).ok()?,
                None => built.objectives([objective_terms]).ok()?,
            };
            let level_id = *ids.first()?;
            let orig_level = ids.get(1).copied();
            let built_model = Arc::new(built.build());
            let mut copy = engine::Engine::new(
                Arc::clone(&built_model),
                engine::settings::Settings::default(),
            );
            let given: Vec<basis::Status> = statuses.into_iter().chain(row_statuses).collect();
            if iterate.is_some()
                && let Ok(warm) = basis::Snapshot::from_statuses(&built_model, &given)
            {
                let _ = copy.load(&warm);
            }

            let has_binaries = distances.iter().any(Distance::binary);
            let has_non_binary = distances.iter().any(|distance| !distance.binary());
            let stage_count = distances
                .iter()
                .filter(|distance| !has_binaries || distance.binary())
                .count();
            let fade = blended
                .then(|| base::FadeSchedule::new(stage_count, &costs))
                .flatten();

            Some(Projection {
                base: base::BaseModel {
                    columns: base_bounds,
                    rows: base_rows,
                    costs,
                    nonzeros,
                },
                columns,
                base_rows: base_row_ids,
                level: level_id,
                orig_level,
                distances,
                has_binaries,
                has_non_binary,
                fade,
                copy,
                prior_apart: tally::Apart::default(),
                prior_corrected: tally::Corrected::default(),
                interior: BTreeMap::new(),
                aimed: None,
            })
        }

        pub(crate) fn engine_mut(&mut self) -> &mut engine::Engine {
            &mut self.copy
        }

        pub(crate) fn engine(&self) -> &engine::Engine {
            &self.copy
        }

        pub(crate) fn columns(&self) -> &[column::Id] {
            &self.columns
        }

        pub(crate) fn distances(&self) -> &[Distance] {
            &self.distances
        }

        pub(crate) fn has_binaries(&self) -> bool {
            self.has_binaries
        }

        pub(crate) fn has_non_binary(&self) -> bool {
            self.has_non_binary
        }

        pub(crate) fn fade_rounds(&self) -> usize {
            self.fade.as_ref().map_or(0, base::FadeSchedule::len)
        }

        pub(crate) fn level(&self) -> objective::Id {
            self.level
        }

        pub(crate) fn nonzeros(&self) -> u64 {
            self.base.nonzeros
        }

        pub(crate) fn kept(&self) -> (tally::Apart, tally::Corrected) {
            let counted =
                accounting::Counted::between(counter::Counters::default(), self.copy.counters());
            let cur_apart = tally::Apart::pumping(
                counted.pivots(),
                counted.touched(),
                tally::Apart::engine(
                    counted.factored(),
                    counted.updated(),
                    counted.eliminated(),
                    counted.replaced(),
                ),
            );

            (
                self.prior_apart.add(cur_apart),
                self.prior_corrected.add(counted.corrected()),
            )
        }

        // Solves a bounded continuous LP completion (`<= 512` pivots) with all integer columns
        // fixed at `rounded` and the original level objective active, avoiding expensive exact
        // completion in the evaluator on LP-infeasible integer proposals.
        pub(crate) fn complete_continuous(
            &mut self,
            rounded: &[i64],
            integer_slots: &[usize],
            continuous_slots: &[usize],
            weights: work::Weights,
        ) -> (ContinuousCompletion, work::Units, u64) {
            let Some(orig_level) = self.orig_level else {
                return (
                    ContinuousCompletion::FeasibleIntegral,
                    work::Units::new(0),
                    0,
                );
            };
            let before = self.copy.counters();
            let mark = self.copy.mark();

            for &slot in integer_slots {
                let Some(&col_id) = self.columns.get(slot) else {
                    let _ = self.copy.undo(mark);
                    return (ContinuousCompletion::Infeasible, work::Units::new(0), 0);
                };
                let Some(&val) = rounded.get(slot) else {
                    let _ = self.copy.undo(mark);
                    return (ContinuousCompletion::Infeasible, work::Units::new(0), 0);
                };
                let Some(held) = self.copy.bounds(bound::Target::Column(col_id)) else {
                    let _ = self.copy.undo(mark);
                    return (ContinuousCompletion::Infeasible, work::Units::new(0), 0);
                };
                if held.lower() < val {
                    match self.copy.tighten(col_id, bound::Side::Lower, val) {
                        Ok(bound::Tightened::Applied | bound::Tightened::Unchanged) => {}
                        Ok(bound::Tightened::Empty) | Err(_) => {
                            let _ = self.copy.undo(mark);
                            return (ContinuousCompletion::Infeasible, work::Units::new(0), 0);
                        }
                    }
                }
                if held.upper() > val {
                    match self.copy.tighten(col_id, bound::Side::Upper, val) {
                        Ok(bound::Tightened::Applied | bound::Tightened::Unchanged) => {}
                        Ok(bound::Tightened::Empty) | Err(_) => {
                            let _ = self.copy.undo(mark);
                            return (ContinuousCompletion::Infeasible, work::Units::new(0), 0);
                        }
                    }
                }
            }

            if self.copy.activate(orig_level).is_err() {
                let _ = self.copy.undo(mark);
                return (
                    ContinuousCompletion::FeasibleIntegral,
                    work::Units::new(0),
                    0,
                );
            }
            let solved = self.copy.solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(512),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            });
            let result = match solved {
                Ok(outcome::Outcome::Optimal(view)) => {
                    let mut completed = rounded.to_vec();
                    let mut all_integral = true;
                    for &slot in continuous_slots {
                        let Some(&col_id) = self.columns.get(slot) else {
                            all_integral = false;
                            break;
                        };
                        let Some(val) = view.value(col_id) else {
                            all_integral = false;
                            break;
                        };
                        let nearest = val.round();
                        if !val.is_finite()
                            || (val - nearest).abs() > 1e-9
                            || nearest < i64::MIN as f64
                            || nearest >= (1_u64 << 63) as f64
                        {
                            all_integral = false;
                            break;
                        }
                        if let Some(target) = completed.get_mut(slot) {
                            *target = nearest as i64;
                        }
                    }
                    if all_integral {
                        ContinuousCompletion::FeasibleComplete(completed)
                    } else {
                        ContinuousCompletion::FeasibleIntegral
                    }
                }
                Ok(outcome::Outcome::Cutoff(_)) => ContinuousCompletion::FeasibleIntegral,
                Ok(outcome::Outcome::Infeasible(_) | outcome::Outcome::Unsolved(_)) | Err(_) => {
                    ContinuousCompletion::Infeasible
                }
            };
            let _ = self.copy.undo(mark);
            let _ = self.copy.activate(self.level);
            let after = self.copy.counters();
            let rows = u64::from(self.copy.model().rows());
            let spent = accounting::Spent::between(before, after, weights, rows);
            (result, spent.work(), spent.pivots())
        }

        // Aims the projection LP at `targets` for `stage` and optional `fade_round`, avoiding `d_j`
        // and linking rows whenever `t_j == lb_j` or `t_j == ub_j` when no interior targets remain,
        // while keeping already-allocated split slacks in place across bound visits if any other
        // interior target stays active so only `restrict`/`relax` RHS updates are needed.
        pub(crate) fn aim(
            &mut self,
            stage: rounding::Stage,
            fade_round: Option<usize>,
            targets: &[i64],
            weights: work::Weights,
        ) -> (bool, work::Units) {
            let blend = fade_round.and_then(|round| {
                let (share, kept) = self.fade.as_ref()?.round(round)?;
                Some((round, share, kept))
            });
            let active_round = blend.map(|(round, _, _)| round);

            let mut boundary: Vec<(usize, i8)> = Vec::new();
            let mut interior: Vec<(usize, i64)> = Vec::new();
            let mut deferred: Vec<(usize, i64)> = Vec::new();
            for (idx, (distance, raw_target)) in self.distances.iter().zip(targets).enumerate() {
                if !stage.counts(distance) {
                    continue;
                }
                let (lower, upper) = distance.bounds();
                let target = (*raw_target).clamp(lower, upper.max(lower));
                if target == lower {
                    deferred.push((idx, lower));
                    boundary.push((idx, 1));
                } else if target == upper {
                    deferred.push((idx, upper));
                    boundary.push((idx, -1));
                } else {
                    interior.push((idx, target));
                }
            }

            if !interior.is_empty()
                && let Some(ref prev) = self.aimed
                && prev.stage == stage
                && prev.fade_round == active_round
                && interior
                    .iter()
                    .all(|(idx, _)| self.interior.contains_key(idx))
                && boundary.iter().all(|(idx, sign)| {
                    self.interior.contains_key(idx) || prev.boundary.contains(&(*idx, *sign))
                })
                && prev.boundary.iter().all(|(idx, sign)| {
                    self.interior.contains_key(idx) || boundary.contains(&(*idx, *sign))
                })
            {
                let mut combined = interior;
                for (idx, val) in deferred {
                    if self.interior.contains_key(&idx) {
                        combined.push((idx, val));
                    }
                }
                let moved = self.aim_interior(&combined);
                return (moved, work::Units::new(0));
            }

            let interior_indices: Vec<usize> = interior.iter().map(|(idx, _)| *idx).collect();
            let next_state = base::AimedState {
                stage,
                fade_round: active_round,
                boundary: boundary.clone(),
                interior: interior_indices,
            };
            if self.aimed.as_ref() == Some(&next_state) {
                let moved = self.aim_interior(&interior);
                return (moved, work::Units::new(0));
            }

            self.rebuild_for_aim(&boundary, &interior, blend, next_state, weights)
        }

        fn aim_interior(&mut self, interior: &[(usize, i64)]) -> bool {
            for (idx, target) in interior {
                let Some(entry) = self.interior.get_mut(idx) else {
                    return false;
                };
                let Some(negated) = target.checked_neg() else {
                    return false;
                };
                let (below, above) = entry.rows;
                let (held_below, held_above) = entry.sides;
                for (row, held, wanted) in
                    [(below, held_below, negated), (above, held_above, *target)]
                {
                    let moved = match wanted.cmp(&held) {
                        Ordering::Equal => true,
                        Ordering::Greater => {
                            self.copy.restrict(row, bound::Side::Lower, wanted).is_ok()
                        }
                        Ordering::Less => self
                            .copy
                            .relax(bound::Target::Row(row), bound::Side::Lower, wanted)
                            .is_ok(),
                    };
                    if !moved {
                        return false;
                    }
                }
                entry.sides = (negated, *target);
            }

            true
        }

        fn rebuild_for_aim(
            &mut self,
            boundary: &[(usize, i8)],
            interior: &[(usize, i64)],
            blend: Option<(usize, u64, u64)>,
            next_state: base::AimedState,
            weights: work::Weights,
        ) -> (bool, work::Units) {
            let prev_basis = self.copy.basis(basis::Weights::Drop);
            let (apart, corrected) = self.kept();
            let Some(rebuilt) = self.base.rebuild(
                &prev_basis,
                &self.columns,
                &self.base_rows,
                &self.distances,
                &self.interior,
                interior,
            ) else {
                return (false, work::Units::new(0));
            };

            let Some(obj_terms) = self.base.objective(
                &self.distances,
                self.fade.as_ref(),
                boundary,
                &rebuilt.interior_gaps,
                blend,
            ) else {
                return (false, work::Units::new(0));
            };
            let orig_terms = base::terms(self.base.costs.iter().copied());
            let Ok((built, ids)) = (match orig_terms {
                Some(orig) => rebuilt.builder.objectives([obj_terms, orig]),
                None => rebuilt.builder.objectives([obj_terms]),
            }) else {
                return (false, work::Units::new(0));
            };
            let Some(&level_id) = ids.first() else {
                return (false, work::Units::new(0));
            };
            let orig_level = ids.get(1).copied();
            let model = Arc::new(built.build());
            let mut copy =
                engine::Engine::new(Arc::clone(&model), engine::settings::Settings::default());
            let given: Vec<basis::Status> = rebuilt
                .col_statuses
                .into_iter()
                .chain(rebuilt.row_statuses)
                .collect();
            if let Ok(warm) = basis::Snapshot::from_statuses(&model, &given) {
                let _ = copy.load(&warm);
            }

            let scan_entries = model
                .nonzeros()
                .saturating_add(u64::from(model.rows()))
                .saturating_add(u64::from(model.columns()));
            self.prior_apart = apart;
            self.prior_corrected = corrected;
            self.level = level_id;
            self.orig_level = orig_level;
            self.copy = copy;
            self.interior = rebuilt.interior;
            self.aimed = Some(next_state);
            let moved = self.aim_interior(interior);

            (moved, weights.touched(scan_entries))
        }
    }

    // One weighted integer column tracked by the projection LP.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) struct Distance {
        slot: usize,
        column: column::Id,
        bounds: (i64, i64),
        weight: i64,
        binary: bool,
    }

    impl Distance {
        pub(crate) fn new(
            slot: usize,
            column: column::Id,
            bounds: (i64, i64),
            (weight, binary): (i64, bool),
        ) -> Distance {
            Distance {
                slot,
                column,
                bounds,
                weight,
                binary,
            }
        }

        pub(crate) fn slot(&self) -> usize {
            self.slot
        }

        pub(crate) fn column(&self) -> column::Id {
            self.column
        }

        pub(crate) fn bounds(&self) -> (i64, i64) {
            self.bounds
        }

        pub(crate) fn weight(&self) -> i64 {
            self.weight
        }

        pub(crate) fn binary(&self) -> bool {
            self.binary
        }
    }

    // One integer column's distance weight and binary classification for the projection LP.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct WeightedColumn {
        pub(crate) slot: usize,
        pub(crate) column: column::Id,
        pub(crate) weight: i64,
        pub(crate) binary: bool,
    }

    // The pump's distance weight of each integer column of the node LP, by its row locks.
    pub(crate) struct Weighted {
        columns: Vec<WeightedColumn>,
    }

    impl Weighted {
        pub(crate) fn new(lp: &lp::NodeLp) -> Weighted {
            let formulation = lp.formulation();
            let problem = formulation.problem();
            let mut locks = vec![(false, false); problem.columns().len()];
            for (_, row) in problem.rows().iter() {
                let (lower, upper) = match row.range() {
                    row::Range::AtMost(_) => (false, true),
                    row::Range::AtLeast(_) => (true, false),
                    row::Range::Equal(_) | row::Range::Between(_) => (true, true),
                };
                for (column, value) in row.terms() {
                    let Some((down, up)) = locks.get_mut(column.slot()) else {
                        continue;
                    };
                    let positive = *value > 0;
                    *down = *down || (positive && lower) || (!positive && upper);
                    *up = *up || (positive && upper) || (!positive && lower);
                }
            }
            let columns = formulation
                .map()
                .columns()
                .filter(|(_, kind)| *kind == core_column::Integrality::Integer)
                .filter_map(|(id, _)| {
                    let (down, up) = locks.get(id.slot()).copied()?;
                    let held = lp.engine().bounds(bound::Target::Column(id.column()))?;
                    let binary = held.lower() >= 0 && held.upper() <= 1;
                    let weight = match down == up {
                        true => 1,
                        false => 0,
                    };

                    Some(WeightedColumn {
                        slot: id.slot(),
                        column: id.column(),
                        weight,
                        binary,
                    })
                })
                .collect();

            Weighted { columns }
        }

        pub(crate) fn columns(&self) -> &[WeightedColumn] {
            &self.columns
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::control::work;
        use milp_core::lp::{self, formulation};
        use milp_core::model::column as core_column;
        use milp_core::model::{builder, level, row as core_row};
        use milp_simplex::{bound, column, objective, outcome, row, solve};

        use crate::tree::pump::{projection, rounding};

        fn make_lp(
            columns: &[(i64, i64)],
            rows: &[(Vec<i64>, row::Range)],
            costs: &[(usize, i64)],
        ) -> Option<(lp::NodeLp, objective::Id)> {
            let mut built = builder::Builder::new();
            let mut ids = Vec::with_capacity(columns.len());
            for &(lower, upper) in columns {
                let bounds = column::Bounds::new(lower, upper).ok()?;
                let id = built
                    .column(bounds, core_column::Integrality::Integer)
                    .ok()?;
                ids.push(id);
            }
            for (slot, (coeffs, range)) in rows.iter().enumerate() {
                let terms: Vec<(core_column::Id, i64)> = ids
                    .iter()
                    .zip(coeffs)
                    .filter(|(_, value)| **value != 0)
                    .map(|(id, value)| (*id, *value))
                    .collect();
                let tag = core_row::Tag::new(u32::try_from(slot).unwrap_or(0));
                built
                    .row(terms, *range, core_row::Origin::Model(tag))
                    .ok()?;
            }
            let obj_terms: Vec<(core_column::Id, i64)> = costs
                .iter()
                .filter_map(|&(slot, cost)| Some((*ids.get(slot)?, cost)))
                .collect();
            let obj_id = built.objective(obj_terms).ok()?;
            built
                .level(level::Level::new(
                    obj_id,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .ok()?;
            let problem = Arc::new(built.build());
            let form = formulation::Formulation::new(problem).ok()?;
            let level_id = form.objective(milp_core::model::level::Id::new(0))?.id();
            let mut node_lp = lp::NodeLp::new(form);
            let _ = node_lp.engine_mut().solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(500),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            });

            Some((node_lp, level_id))
        }

        fn weighted_all(lp: &lp::NodeLp) -> Vec<projection::WeightedColumn> {
            lp.formulation()
                .map()
                .columns()
                .filter_map(|(id, _)| {
                    let held = lp.engine().bounds(bound::Target::Column(id.column()))?;
                    let binary = held.lower() >= 0 && held.upper() <= 1;
                    Some(projection::WeightedColumn {
                        slot: id.slot(),
                        column: id.column(),
                        weight: 1,
                        binary,
                    })
                })
                .collect()
        }

        fn solve_l1(proj: &mut projection::Projection) -> Option<Vec<f64>> {
            let cols = proj.columns().to_vec();
            let out = proj.engine_mut().solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(500),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            });
            let Ok(outcome::Outcome::Optimal(view)) = out else {
                return None;
            };
            cols.iter()
                .map(|col| view.value(*col))
                .collect::<Option<Vec<f64>>>()
        }

        #[test]
        fn binary_targets_allocate_zero_auxiliary_columns_or_rows_across_flips() {
            let built = make_lp(
                &[(0, 1), (0, 1), (0, 1)],
                &[(vec![1, 1, 1], row::Range::AtLeast(1))],
                &[(0, 1), (1, 2), (2, 3)],
            );
            assert!(built.is_some());
            let Some((lp, level)) = built else {
                return;
            };
            let weighted = weighted_all(&lp);
            let proj_opt = projection::Projection::build(&lp, level, &weighted, false);
            assert!(proj_opt.is_some());
            let Some(mut proj) = proj_opt else {
                return;
            };
            let base_cols = proj.engine().model().columns();
            let base_rows = proj.engine().model().rows();

            for (targets, expected_l1) in [
                ([0, 0, 0], 1.0),
                ([1, 0, 0], 0.0),
                ([0, 1, 1], 0.0),
                ([1, 1, 1], 0.0),
            ] {
                let (ok, _) = proj.aim(
                    rounding::Stage::Binaries,
                    None,
                    &targets,
                    work::Weights::default(),
                );
                assert!(ok);
                assert_eq!(proj.engine().model().columns(), base_cols);
                assert_eq!(proj.engine().model().rows(), base_rows);
                let sol_opt = solve_l1(&mut proj);
                assert!(sol_opt.is_some());
                let Some(sol) = sol_opt else {
                    return;
                };
                let l1: f64 = sol
                    .iter()
                    .zip(targets)
                    .map(|(x, t)| (*x - t as f64).abs())
                    .sum();
                assert!(
                    (l1 - expected_l1).abs() < 1e-6,
                    "targets={targets:?} sol={sol:?} l1={l1}"
                );
            }
        }

        #[test]
        fn boundary_and_interior_general_integer_targets_match_exact_l1() {
            // 2*x0 + x1 >= 3 with x0 in [0, 4], x1 in [1, 5]
            let built = make_lp(
                &[(0, 4), (1, 5)],
                &[(vec![2, 1], row::Range::AtLeast(3))],
                &[(0, 3), (1, 1)],
            );
            assert!(built.is_some());
            let Some((lp, level)) = built else {
                return;
            };
            let weighted = weighted_all(&lp);
            let proj_opt = projection::Projection::build(&lp, level, &weighted, false);
            assert!(proj_opt.is_some());
            let Some(mut proj) = proj_opt else {
                return;
            };
            let base_cols = proj.engine().model().columns();
            let base_rows = proj.engine().model().rows();

            // Both at bounds: zero d_j columns or extra rows.
            let (ok, _) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[0, 1],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(proj.engine().model().columns(), base_cols);
            assert_eq!(proj.engine().model().rows(), base_rows);
            let sol_lb = solve_l1(&mut proj).unwrap_or_default();
            let l1_lb: f64 = sol_lb
                .iter()
                .zip([0_i64, 1])
                .map(|(x, t)| (*x - t as f64).abs())
                .sum();
            // Min |x0 - 0| + |x1 - 1| s.t. 2*x0 + x1 >= 3, x0 in [0,4], x1 in [1,5] is at (1, 1) -> L1 = 1.0
            assert!((l1_lb - 1.0).abs() < 1e-6, "sol_lb={sol_lb:?}");

            // Flip both to upper bounds: still zero d_j columns or extra rows.
            let (ok, _) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[4, 5],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(proj.engine().model().columns(), base_cols);
            assert_eq!(proj.engine().model().rows(), base_rows);
            let sol_ub = solve_l1(&mut proj).unwrap_or_default();
            let l1_ub: f64 = sol_ub
                .iter()
                .zip([4_i64, 5])
                .map(|(x, t)| (*x - t as f64).abs())
                .sum();
            assert!(l1_ub < 1e-6, "sol_ub={sol_ub:?}");

            // One boundary (x0 = 0), one interior (x1 = 3): allocates 1 d_j column and 2 linking rows.
            let (ok, _) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[0, 3],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(proj.engine().model().columns(), base_cols + 1);
            assert_eq!(proj.engine().model().rows(), base_rows + 2);
            let sol_mix = solve_l1(&mut proj).unwrap_or_default();
            let l1_mix: f64 = sol_mix
                .iter()
                .zip([0_i64, 3])
                .map(|(x, t)| (*x - t as f64).abs())
                .sum();
            // Min x0 + |x1 - 3| s.t. 2*x0 + x1 >= 3 is at (0, 3) -> L1 = 0.0
            assert!(l1_mix < 1e-6, "sol_mix={sol_mix:?}");

            // Move interior target x1 from 3 -> 2 (still interior, zero rebuild):
            let (ok, extra) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[0, 2],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(extra, work::Units::new(0));
            let sol_mix2 = solve_l1(&mut proj).unwrap_or_default();
            let l1_mix2: f64 = sol_mix2
                .iter()
                .zip([0_i64, 2])
                .map(|(x, t)| (*x - t as f64).abs())
                .sum();
            // Min x0 + |x1 - 2| s.t. 2*x0 + x1 >= 3 is at (0.5, 2) -> L1 = 0.5
            assert!((l1_mix2 - 0.5).abs() < 1e-6, "sol_mix2={sol_mix2:?}");

            // Flip back to boundaries: drops d_j and linking rows cleanly.
            let (ok, _) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[4, 1],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(proj.engine().model().columns(), base_cols);
            assert_eq!(proj.engine().model().rows(), base_rows);
        }

        #[test]
        fn blended_objective_handles_boundary_and_interior_targets() {
            let built = make_lp(
                &[(0, 1), (0, 5)],
                &[(vec![1, 1], row::Range::AtLeast(3))],
                &[(0, 4), (1, 1)],
            );
            assert!(built.is_some());
            let Some((lp, level)) = built else {
                return;
            };
            let weighted = weighted_all(&lp);
            let proj_opt = projection::Projection::build(&lp, level, &weighted, true);
            assert!(proj_opt.is_some());
            let Some(mut proj) = proj_opt else {
                return;
            };
            assert!(proj.fade_rounds() > 1);
            for round in [0_usize, 1, 5] {
                let (ok, _) = proj.aim(
                    rounding::Stage::Binaries,
                    Some(round),
                    &[1, 3],
                    work::Weights::default(),
                );
                assert!(ok);
                assert!(solve_l1(&mut proj).is_some());
            }
        }

        #[test]
        fn wide_and_free_integer_columns_are_skipped_without_failing_interior_aim() {
            let limit = column::Bounds::LIMIT;
            let half = limit / 2;
            // x0 is normal [0, 4], while x1 [-limit, limit], x2 [0, limit], x3 [-half, half] exceed
            // representable `d_j` / linking row activity limits on interior targets.
            let built = make_lp(
                &[(0, 4), (-limit, limit), (0, limit), (-half, half)],
                &[(vec![1, 0, 0, 0], row::Range::AtLeast(1))],
                &[(0, 1)],
            );
            assert!(built.is_some());
            let Some((lp, level)) = built else {
                return;
            };
            let weighted = weighted_all(&lp);
            let proj_opt = projection::Projection::build(&lp, level, &weighted, false);
            assert!(proj_opt.is_some());
            let Some(mut proj) = proj_opt else {
                return;
            };
            assert_eq!(proj.distances().len(), 1);
            assert_eq!(
                proj.distances().first().map(projection::Distance::slot),
                Some(0)
            );

            let (ok, _) = proj.aim(
                rounding::Stage::Integers,
                None,
                &[2, 5, 3, 0],
                work::Weights::default(),
            );
            assert!(ok);
            assert!(solve_l1(&mut proj).is_some());
        }

        #[test]
        fn split_slack_rhs_update_matches_full_rebuild_objective() {
            let built = make_lp(
                &[(0, 5), (0, 5)],
                &[(vec![2, 1], row::Range::AtLeast(3))],
                &[(0, 3), (1, 1)],
            );
            assert!(built.is_some());
            let Some((lp, level)) = built else {
                return;
            };
            let weighted = weighted_all(&lp);
            let mut incremental =
                projection::Projection::build(&lp, level, &weighted, false).unwrap();

            let (ok, _) = incremental.aim(
                rounding::Stage::Integers,
                None,
                &[2, 3],
                work::Weights::default(),
            );
            assert!(ok);

            let (ok, extra) = incremental.aim(
                rounding::Stage::Integers,
                None,
                &[0, 3],
                work::Weights::default(),
            );
            assert!(ok);
            assert_eq!(extra, work::Units::new(0));
            let inc_sol = solve_l1(&mut incremental).unwrap();
            let inc_l1: f64 = inc_sol
                .iter()
                .zip([0.0_f64, 3.0])
                .map(|(x, t)| (*x - t).abs())
                .sum();

            let mut fresh = projection::Projection::build(&lp, level, &weighted, false).unwrap();
            let (ok, _) = fresh.aim(
                rounding::Stage::Integers,
                None,
                &[0, 3],
                work::Weights::default(),
            );
            assert!(ok);
            let fresh_sol = solve_l1(&mut fresh).unwrap();
            let fresh_l1: f64 = fresh_sol
                .iter()
                .zip([0.0_f64, 3.0])
                .map(|(x, t)| (*x - t).abs())
                .sum();
            assert!((inc_l1 - fresh_l1).abs() < 1e-9);
        }

        #[test]
        fn mixed_integer_pump_completes_continuous_columns_for_evaluator() {
            let mut built = builder::Builder::new();
            let x = built
                .column(
                    column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let y = built
                .column(
                    column::Bounds::new(2, 10).unwrap(),
                    core_column::Integrality::Continuous,
                )
                .unwrap();
            built
                .row(
                    vec![(x, 5), (y, -1)],
                    row::Range::AtLeast(3),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let obj = built.objective(vec![(y, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            let form = formulation::Formulation::new(Arc::new(built.build())).unwrap();
            let lvl = form
                .objective(milp_core::model::level::Id::new(0))
                .unwrap()
                .id();
            let mut node_lp = lp::NodeLp::new(form);
            let _ = node_lp.engine_mut().solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(500),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            });
            let weighted = weighted_all(&node_lp);
            let mut proj = projection::Projection::build(&node_lp, lvl, &weighted, true).unwrap();

            let (infeas, _, _) =
                proj.complete_continuous(&[0, 2], &[0], &[1], work::Weights::default());
            assert_eq!(infeas, projection::ContinuousCompletion::Infeasible);

            let (feas, _, _) =
                proj.complete_continuous(&[1, 10], &[0], &[1], work::Weights::default());
            assert_eq!(
                feas,
                projection::ContinuousCompletion::FeasibleComplete(vec![1, 2])
            );
        }

        #[test]
        fn pump_work_budget_respects_work_multiplier() {
            let grain = work::Units::new(100);
            let settings = crate::tree::pump::Settings {
                work: 5,
                grains: 0,
                ..crate::tree::pump::Settings::default()
            };
            assert_eq!(
                crate::tree::pump::cap_units(work::Units::new(100), settings, grain),
                work::Units::new(500)
            );
        }
    }
}
pub(crate) mod rounding {
    //! Rounding by propagation, cycle perturbation, and stage control for the feasibility pump.
    //!
    //! # References
    //!
    //! - Matteo Fischetti, Domenico Salvagnin (2009). Feasibility pump 2.0. Mathematical Programming Computation 1(2-3):201-222.
    //! - Livio Bertacco, Matteo Fischetti, Andrea Lodi (2007). A feasibility pump heuristic for general mixed-integer problems. Discrete Optimization 4(1):63-76.

    use std::collections::VecDeque;

    use milp_core::control::{self, job, tally, work};
    use milp_core::lp::propagation::activity;
    use milp_core::lp::{accounting, boxes};
    use milp_core::model::{column, problem};
    use milp_core::space::{self, shared};
    use milp_simplex::{objective, outcome, solve};

    use crate::heur::{candidate, draw, evaluator};
    use crate::tree::pump::projection;
    use crate::tree::{lowered, pump};

    // The pump's rounding of an LP point: over the problem's rows and the root's boxes at the seat,
    // on activities of its own, the binary columns first and then the other integer columns, each
    // least fractional first, ties by column, fixed at its value rounded into its box as propagation
    // leaves it, every fix propagated; a fix whose propagation empties a box, or that reaches the
    // reading limit, is taken back and the column left to the boxes. Every column ends at its value
    // rounded into the box it ended with.
    pub(crate) struct Rounding<'p> {
        activities: activity::Activities<'p>,
        start: activity::Mark,
        integers: Vec<(column::Id, bool)>,
    }

    impl<'p> Rounding<'p> {
        // Err(touched) when the root's boxes already empty a box.
        pub(crate) fn new(
            problem: &'p problem::MipProblem,
            boxes: &boxes::Boxes,
            limit: u64,
        ) -> Result<Rounding<'p>, u64> {
            let mut activities = activity::Activities::within(problem, boxes);
            if activities.propagate(limit) == activity::Verdict::Empty {
                return Err(activities.touched());
            }
            let start = activities.mark();
            let integers = problem
                .columns()
                .iter()
                .filter(|(_, listed)| listed.integrality() == column::Integrality::Integer)
                .map(|(id, _)| {
                    let binary = activities
                        .range(id)
                        .is_some_and(|(lower, upper)| lower >= 0 && upper <= 1);
                    (id, binary)
                })
                .collect();

            Ok(Rounding {
                activities,
                start,
                integers,
            })
        }

        pub(crate) fn touched(&self) -> u64 {
            self.activities.touched()
        }

        // The point the rounding of `values`, by the problem's columns, ends at, and whether every
        // integer column was fixed with its propagation holding, reading at most up to `limit`
        // entries in all. On propagation failure, tries the opposite integer side with bounded
        // backtracking (`<= MAX_BACKTRACKS`).
        pub(crate) fn round(&mut self, values: &[f64], limit: u64) -> (Vec<i64>, bool) {
            const MAX_BACKTRACKS: u32 = 10;

            self.activities.undo(self.start);
            let value = |id: column::Id| values.get(id.slot()).copied().unwrap_or(0.0);
            let mut order: Vec<(bool, f64, column::Id)> = self
                .integers
                .iter()
                .map(|(id, binary)| {
                    let at = value(*id);
                    (!*binary, (at - at.round()).abs(), *id)
                })
                .collect();
            order.sort_by(|left, right| {
                left.0
                    .cmp(&right.0)
                    .then(left.1.total_cmp(&right.1))
                    .then(left.2.cmp(&right.2))
            });

            struct Decision {
                idx: usize,
                mark: activity::Mark,
                id: column::Id,
                opposite: i128,
            }

            let mut stack: Vec<Decision> = Vec::new();
            let mut backtracks: u32 = 0;
            let mut idx: usize = 0;
            let mut held = true;

            'outer: while let Some(&(_, _, id)) = order.get(idx) {
                let Some((lower, upper)) = self.activities.range(id) else {
                    held = false;
                    break;
                };
                if lower == upper {
                    idx = idx.saturating_add(1);
                    continue;
                }
                let (primary, opposite_opt) = Rounding::sides(value(id), (lower, upper));
                let mark = self.activities.mark();
                match self.activities.fix(id, primary, limit) {
                    activity::Verdict::Holds => {
                        if let Some(opposite) = opposite_opt {
                            stack.push(Decision {
                                idx,
                                mark,
                                id,
                                opposite,
                            });
                        }
                        idx = idx.saturating_add(1);
                        continue;
                    }
                    activity::Verdict::Spent => {
                        self.activities.undo(mark);
                        held = false;
                        break;
                    }
                    activity::Verdict::Empty => {
                        self.activities.undo(mark);
                    }
                }

                if let Some(opposite) = opposite_opt
                    && backtracks < MAX_BACKTRACKS
                {
                    backtracks = backtracks.saturating_add(1);
                    let mark_alt = self.activities.mark();
                    match self.activities.fix(id, opposite, limit) {
                        activity::Verdict::Holds => {
                            idx = idx.saturating_add(1);
                            continue;
                        }
                        activity::Verdict::Spent => {
                            self.activities.undo(mark_alt);
                            held = false;
                            break;
                        }
                        activity::Verdict::Empty => {
                            self.activities.undo(mark_alt);
                        }
                    }
                }

                while backtracks < MAX_BACKTRACKS {
                    let Some(prev) = stack.pop() else {
                        break;
                    };
                    backtracks = backtracks.saturating_add(1);
                    self.activities.undo(prev.mark);
                    match self.activities.fix(prev.id, prev.opposite, limit) {
                        activity::Verdict::Holds => {
                            idx = prev.idx.saturating_add(1);
                            continue 'outer;
                        }
                        activity::Verdict::Spent => {
                            self.activities.undo(prev.mark);
                            held = false;
                            break 'outer;
                        }
                        activity::Verdict::Empty => {
                            self.activities.undo(prev.mark);
                        }
                    }
                }

                held = false;
                break;
            }

            let point = (0..values.len())
                .map(|slot| {
                    let id = column::Id::new(u32::try_from(slot).unwrap_or(u32::MAX));
                    let (lower, upper) = self.activities.range(id).unwrap_or((0, 0));
                    i64::try_from(Rounding::nearest(value(id), (lower, upper))).unwrap_or(0)
                })
                .collect();

            (point, held)
        }

        fn sides(value: f64, (lower, upper): (i128, i128)) -> (i128, Option<i128>) {
            let primary = Rounding::nearest(value, (lower, upper));
            let clamped_upper = upper.max(lower);
            if !value.is_finite() || value.abs() >= 9.0e15 {
                let alt = match primary < clamped_upper {
                    true => primary.saturating_add(1),
                    false => primary.saturating_sub(1),
                }
                .clamp(lower, clamped_upper);
                return (primary, (alt != primary).then_some(alt));
            }
            let fl = i128::from(value.floor() as i64).clamp(lower, clamped_upper);
            let cl = i128::from(value.ceil() as i64).clamp(lower, clamped_upper);
            let opposite = if fl != cl {
                if primary == fl { cl } else { fl }
            } else if primary < clamped_upper && value >= primary as f64 {
                primary.saturating_add(1)
            } else if primary > lower {
                primary.saturating_sub(1)
            } else {
                primary.saturating_add(1)
            }
            .clamp(lower, clamped_upper);

            (primary, (opposite != primary).then_some(opposite))
        }

        // The value rounded to the nearest integer, then into the box.
        fn nearest(value: f64, (lower, upper): (i128, i128)) -> i128 {
            let whole = value.round();
            // A value past the range an f64 holds every integer of takes the lower bound.
            let rounded = match whole.is_finite() && whole.abs() < 9.0e15 {
                true => i128::from(whole as i64),
                false => lower,
            };

            rounded.clamp(lower, upper.max(lower))
        }
    }

    impl<'p, 'c, S, A> super::Pump<'p, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // The point the search's engine stands at, by the problem's columns, while it still reads its
        // last solve.
        pub(super) fn vertex(&self) -> Option<Vec<f64>> {
            let iterate = self.lp.engine().iterate()?;

            self.lp
                .formulation()
                .map()
                .columns()
                .map(|(id, _)| iterate.value(id.column()))
                .collect()
        }

        // The copy solved under `objective` when given, from where it stands, in chunks whose pivots
        // are sized from the work per pivot so far, until an optimum or what is left is spent, or
        // the job's check after a chunk, which reads the copy's work reached through `pace`, stops
        // it: its point by the problem's columns, read through its iterate, none when it ended short
        // of an optimum, with the work and pivots it took.
        pub(super) fn solve(
            projection: &mut projection::Projection,
            objective: Option<objective::Id>,
            (left, per_pivot, grain): (work::Units, work::Units, work::Units),
            weights: work::Weights,
            (job, pace): (Option<&job::Job>, &mut job::Pace),
        ) -> (Option<Vec<f64>>, work::Units, u64) {
            let rows = u64::from(projection.engine().model().rows());
            let before = projection.engine().counters();
            if let Some(objective) = objective
                && projection.engine_mut().activate(objective).is_err()
            {
                return (None, work::Units::new(0), 0);
            }
            let mut per_pivot = per_pivot;
            let mut taken = accounting::Spent::between(before, before, weights, rows);
            let mut accrued = work::Units::new(0);
            let solved = loop {
                let chunk = projection.engine().counters();
                // Bound each chunk to one grain of work so checks stay paced without reading remaining
                // job budget (preserving strict prefix determinism).
                let room = left.less(taken.work()).min(grain);
                let allowed = (room.get() / per_pivot.get().max(1))
                    .clamp(super::Pump::<S, A>::CHUNK, u64::from(u32::MAX));
                let request = solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(u32::try_from(allowed).unwrap_or(u32::MAX)),
                    },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                };
                let ended = match projection.engine_mut().solve(request) {
                    Ok(outcome::Outcome::Optimal(_)) => Some(true),
                    Ok(outcome::Outcome::Unsolved(outcome::Unsolved {
                        cause: outcome::Cause::Budget,
                        ..
                    })) => None,
                    _ => Some(false),
                };
                let after = projection.engine().counters();
                let step = accounting::Spent::between(chunk, after, weights, rows);
                if let Some(each) = step.work().get().checked_div(step.pivots()) {
                    per_pivot = work::Units::new(each.max(1));
                }
                taken = accounting::Spent::between(before, after, weights, rows);
                if pace.active() {
                    let (kept, corrected) = super::Pump::<S, A>::kept(projection);
                    pace.reach(tally::Tally::apart(kept).add(tally::Tally::corrected(corrected)));
                }
                if let Some(job) = job {
                    job.accrue(step.work());
                    accrued = accrued.add(step.work());
                    if ended.is_none() && job.at(control::Point::Heuristic) != job::Verdict::Go {
                        break false;
                    }
                }
                match ended {
                    Some(optimal) => break optimal,
                    None if taken.work() >= left || step.work().get() == 0 => break false,
                    None => {}
                }
            };
            // The chunks priced one at a time can come to more than the solve priced whole.
            if let Some(job) = job {
                job.withdraw(accrued.less(taken.work()));
            }
            // The copy's point, read through its iterate once the solve reached an optimum.
            let values = solved
                .then(|| {
                    let iterate = projection.engine().iterate()?;
                    projection
                        .columns()
                        .iter()
                        .map(|column| iterate.value(*column))
                        .collect::<Option<Vec<f64>>>()
                })
                .flatten();

            (values, taken.work(), taken.pivots())
        }

        // An integral or completed point through the evaluator on the problem with no rank to
        // beat, with the work the domain's acceptance took.
        pub(super) fn offer_candidate(
            &mut self,
            cand: candidate::Candidate,
        ) -> (shared::Offered, work::Units) {
            let mut meter = work::Meter::default();
            let evaluated = evaluator::Evaluator.evaluate(
                cand,
                self.lp.formulation().problem(),
                &space::Identity,
                self.context.domain(),
                None,
                &mut meter,
            );
            self.shared.count(meter.tally());
            let taken = match evaluated {
                Ok(solution) => match solution.outward(self.context.domain()) {
                    Some(solution) => self.shared.offer(solution),
                    None => shared::Offered::Kept,
                },
                Err(
                    candidate::Rejection::NotBetter
                    | candidate::Rejection::Infeasible
                    | candidate::Rejection::Refused(_),
                ) => shared::Offered::Kept,
            };

            (taken, meter.spent())
        }

        // The job's check between rounds, with the work the rounds have spent so far counted first,
        // less what the copy's solves counted as they went.
        pub(super) fn stopped(&self, since: Option<work::Units>, spent: work::Units) -> bool {
            job::Job::after(self.shared.job(), since, spent, control::Point::Heuristic).is_some()
        }
    }

    // What the pump does with a rounding that repeats one before it, over the columns its stage reads.
    pub(crate) struct Cycle {
        draw: draw::Draw,
        flips: (u32, u32),
        history: VecDeque<Vec<i64>>,
    }

    impl Cycle {
        const KEPT: usize = 3;

        pub(crate) fn new(draw: draw::Draw, flips: (u32, u32)) -> Cycle {
            Cycle {
                draw,
                flips,
                history: VecDeque::new(),
            }
        }

        // A new stage starts with no history.
        pub(crate) fn clear(&mut self) {
            self.history.clear();
        }

        // The targets the next solve aims at, from the rounding's own and the LP point `at`, both by
        // distance.
        pub(crate) fn next(
            &mut self,
            projection: &projection::Projection,
            stage: Stage,
            (at, targets): (&[f64], Vec<i64>),
        ) -> Vec<i64> {
            let mut targets = targets;
            let counted: Vec<bool> = projection
                .distances()
                .iter()
                .map(|distance| stage.counts(distance))
                .collect();
            let key = |targets: &[i64]| -> Vec<i64> {
                targets
                    .iter()
                    .zip(&counted)
                    .filter(|(_, counts)| **counts)
                    .map(|(target, _)| *target)
                    .collect()
            };
            let apart = |slot: usize, targets: &[i64]| -> f64 {
                let value = at.get(slot).copied().unwrap_or(0.0);
                let target = targets.get(slot).copied().unwrap_or(0);
                (value - target as f64).abs()
            };
            let held = key(&targets);
            if self.history.back() == Some(&held) {
                let (least, most) = self.flips;
                let count = self.draw.between(u64::from(least), u64::from(most));
                let mut farthest: Vec<(f64, usize)> = (0..targets.len())
                    .filter(|slot| counted.get(*slot).copied().unwrap_or(false))
                    .map(|slot| (apart(slot, &targets), slot))
                    .filter(|(gap, _)| *gap > 0.0)
                    .collect();
                farthest
                    .sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
                let chosen: Vec<usize> = farthest
                    .into_iter()
                    .take(usize::try_from(count).unwrap_or(usize::MAX))
                    .map(|(_, slot)| slot)
                    .collect();
                for slot in chosen {
                    Cycle::flip(projection, at, &mut targets, slot);
                }
            } else if self.history.contains(&held) {
                for slot in 0..targets.len() {
                    if !counted.get(slot).copied().unwrap_or(false) {
                        continue;
                    }
                    let drawn = self.draw.below(1_001).unwrap_or(0);
                    let shake = (drawn as f64 / 1_000.0 - 0.3).max(0.0);
                    if apart(slot, &targets) + shake > 0.5 {
                        Cycle::flip(projection, at, &mut targets, slot);
                    }
                }
            }
            self.history.push_back(key(&targets));
            while self.history.len() > Cycle::KEPT {
                self.history.pop_front();
            }

            targets
        }

        // A binary column to its other bound, an integer one a step toward the LP point, within its
        // box.
        fn flip(projection: &projection::Projection, at: &[f64], targets: &mut [i64], slot: usize) {
            let (Some(distance), Some(target)) =
                (projection.distances().get(slot), targets.get_mut(slot))
            else {
                return;
            };
            let (lower, upper) = distance.bounds();
            let value = at.get(slot).copied().unwrap_or(0.0);
            let moved = match distance.binary() {
                true => lower.saturating_add(upper).saturating_sub(*target),
                false if value > *target as f64 => target.saturating_add(1),
                false => target.saturating_sub(1),
            };
            *target = moved.clamp(lower, upper.max(lower));
        }
    }

    // Which columns the pump's distance reads: the binary ones, then every integer column.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Stage {
        Binaries,
        Integers,
    }

    impl Stage {
        // The binary stage where the copy weighs a binary column, else the integer one.
        pub(crate) fn first(projection: &projection::Projection) -> Stage {
            match projection.has_binaries() {
                true => Stage::Binaries,
                false => Stage::Integers,
            }
        }

        // The stage after this one: the integer stage after the binary one where some weighted
        // integer column is not binary; none after the integer stage.
        pub(crate) fn next(self, projection: &projection::Projection) -> Option<Stage> {
            match self {
                Stage::Binaries => projection.has_non_binary().then_some(Stage::Integers),
                Stage::Integers => None,
            }
        }

        pub(crate) fn counts(self, distance: &projection::Distance) -> bool {
            match self {
                Stage::Binaries => distance.binary(),
                Stage::Integers => true,
            }
        }

        pub(crate) fn rounds(self, settings: pump::Settings) -> u32 {
            match self {
                Stage::Binaries => settings.binary_rounds,
                Stage::Integers => settings.integer_rounds,
            }
        }

        pub(crate) fn stall_cap(self) -> u32 {
            match self {
                Stage::Binaries => 70,
                Stage::Integers => 200,
            }
        }

        // The weighted distance of the LP point `at`, by distance, from the targets over the columns
        // the stage reads.
        pub(crate) fn distance(
            self,
            projection: &projection::Projection,
            at: &[f64],
            targets: &[i64],
        ) -> f64 {
            projection
                .distances()
                .iter()
                .zip(at.iter().zip(targets))
                .filter(|(distance, _)| self.counts(distance))
                .map(|(distance, (value, target))| {
                    (value - *target as f64).abs() * distance.weight() as f64
                })
                .sum()
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::lp::{self, boxes, formulation};
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, level};
        use milp_simplex::{column, row};

        use crate::tree::pump::rounding;

        fn build_lp(columns: &[(i64, i64)], rows: &[(Vec<i64>, row::Range)]) -> Option<lp::NodeLp> {
            let mut built = builder::Builder::new();
            let mut ids = Vec::with_capacity(columns.len());
            for &(lower, upper) in columns {
                let bounds = column::Bounds::new(lower, upper).ok()?;
                let id = built
                    .column(bounds, core_column::Integrality::Integer)
                    .ok()?;
                ids.push(id);
            }
            for (slot, (coeffs, range)) in rows.iter().enumerate() {
                let terms: Vec<(core_column::Id, i64)> = ids
                    .iter()
                    .zip(coeffs)
                    .filter(|(_, value)| **value != 0)
                    .map(|(id, value)| (*id, *value))
                    .collect();
                let tag = core_row::Tag::new(u32::try_from(slot).unwrap_or(0));
                built
                    .row(terms, *range, core_row::Origin::Model(tag))
                    .ok()?;
            }
            let obj_id = built
                .objective(ids.first().map(|id| vec![(*id, 1)]).unwrap_or_default())
                .ok()?;
            built
                .level(level::Level::new(
                    obj_id,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .ok()?;
            let form = formulation::Formulation::new(Arc::new(built.build())).ok()?;

            Some(lp::NodeLp::new(form))
        }

        #[test]
        fn rounding_backtracks_opposite_side_to_recover_feasibility() {
            let columns = vec![(0, 1); 4];
            let rows = vec![
                (vec![1, 1, 1, 1], row::Range::AtLeast(2)),
                (vec![0, 1, 1, 0], row::Range::AtMost(1)),
                (vec![0, 1, 0, 1], row::Range::AtMost(1)),
                (vec![0, 0, 1, 1], row::Range::AtMost(1)),
            ];
            let lp = build_lp(&columns, &rows);
            assert!(lp.is_some());
            let Some(lp) = lp else {
                return;
            };
            let boxes = boxes::Boxes::read(&lp, &[]);
            assert!(boxes.is_some());
            let Some(boxes) = boxes else {
                return;
            };
            let runner = rounding::Rounding::new(lp.formulation().problem(), &boxes, 10_000);
            assert!(runner.is_ok());
            let Ok(mut runner) = runner else {
                return;
            };

            // x0 = 0.05 rounds first to 0, making both sides of x1 = 0/1 infeasible; backtracking flips
            // x0 from 0 to 1 and yields a valid integral point [1, 0, 0, 1] with held == true.
            let (point, held) = runner.round(&[0.05, 0.40, 0.45, 0.48], 10_000);
            assert!(held);
            assert_eq!(point, vec![1, 0, 0, 1]);
        }

        #[test]
        fn rounding_backtracks_on_general_integer_bounds_and_returns_false_when_unsatisfiable() {
            // 2*(x + y + z) <= 6 conflicts with x + y + z >= 4, though root interval propagation leaves
            // every column at [0, 2]. Fixing primary=1 and opposite=0 both fail, so held == false.
            let columns = vec![(0, 2); 3];
            let rows = vec![
                (vec![1, 1, 0], row::Range::AtMost(2)),
                (vec![1, 0, 1], row::Range::AtMost(2)),
                (vec![0, 1, 1], row::Range::AtMost(2)),
                (vec![1, 1, 1], row::Range::AtLeast(4)),
            ];
            let lp = build_lp(&columns, &rows);
            assert!(lp.is_some());
            let Some(lp) = lp else {
                return;
            };
            let boxes = boxes::Boxes::read(&lp, &[]);
            assert!(boxes.is_some());
            let Some(boxes) = boxes else {
                return;
            };
            let runner = rounding::Rounding::new(lp.formulation().problem(), &boxes, 10_000);
            assert!(runner.is_ok());
            let Ok(mut runner) = runner else {
                return;
            };

            let (_, held) = runner.round(&[0.6, 0.7, 0.8], 10_000);
            assert!(!held);
        }
    }
}

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::control::{self, job, tally, work};
use milp_core::invariant;
use milp_core::lp::{self, boxes, objective};
use milp_core::model::column;
use milp_core::space::{point, record, shared};
use milp_simplex::row as engine_row;

use crate::heur::{self, candidate, draw, first, jump};
use crate::tree::{context, lowered};

pub(super) fn cap_units(
    rooted: work::Units,
    settings: Settings,
    grain: work::Units,
) -> work::Units {
    let raw_cap = rooted
        .get()
        .saturating_mul(u64::from(settings.work))
        .saturating_add(grain.get().saturating_mul(u64::from(settings.grains)));
    let ceiling = grain.get().saturating_mul(64);
    work::Units::new(raw_cap.min(ceiling))
}

/// Settings controlling the root feasibility pump.
///
/// The pump runs at most once per level, on a private copy of the root LP dropped on return,
/// only when setup first-point stages failed to find an incumbent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether the pump runs and whether its projection objective blends the level objective.
    pub mode: Mode,
    /// Root checkpoint where the pump takes its turn.
    pub seat: Seat,
    /// Maximum rounds in the binary-only first stage.
    pub binary_rounds: u32,
    /// Maximum rounds in the all-integer second stage.
    pub integer_rounds: u32,
    /// Work cap multiplier applied to the root LP's work.
    pub work: u32,
    /// Additional work cap grains added beyond `work * root_lp_work`.
    pub grains: u32,
    /// Inclusive `(min, max)` count of columns flipped when a rounding repeats the previous round.
    pub flips: (u32, u32),
}

impl Settings {
    /// Default binary-stage round cap.
    pub const BINARY_ROUNDS: u32 = 10_000;
    /// Default all-integer-stage round cap.
    pub const INTEGER_ROUNDS: u32 = 2_000;
    /// Default root-LP work multiple for the pump's work budget.
    pub const WORK: u32 = 5;
    /// Default extra grains added to the pump's work budget.
    pub const GRAINS: u32 = 8;
    /// Default `(min, max)` flip count range on consecutive repeated roundings.
    pub const FLIPS: (u32, u32) = (10, 30);

    /// Returns `true` when the pump mode is enabled (`Mode::Feasibility` or `Mode::Objective`).
    pub fn on(&self) -> bool {
        self.mode != Mode::Off
    }

    /// Returns default settings with [`Mode::Feasibility`] enabled at [`Seat::RootRound`].
    pub fn feasibility() -> Settings {
        Settings {
            mode: Mode::Feasibility,
            ..Settings::default()
        }
    }

    /// Returns default settings with [`Mode::Objective`] enabled at [`Seat::RootRound`].
    pub fn objective() -> Settings {
        Settings {
            mode: Mode::Objective,
            ..Settings::default()
        }
    }
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            mode: Mode::Off,
            seat: Seat::RootRound,
            binary_rounds: Settings::BINARY_ROUNDS,
            integer_rounds: Settings::INTEGER_ROUNDS,
            work: Settings::WORK,
            grains: Settings::GRAINS,
            flips: Settings::FLIPS,
        }
    }
}

/// Operating mode of the root feasibility pump.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Feasibility pump disabled.
    Off,
    /// Project onto minimum weighted L1 distance from the rounded integer point.
    Feasibility,
    /// Blend the level objective into the first stage's projection objective with geometric decay.
    Objective,
}

/// Checkpoint during level opening where the feasibility pump takes its turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Seat {
    /// After the first root cutting-plane round (or at the root node's first settle if no cuts ran).
    RootRound,
    /// Immediately after the root LP finishes, prior to root cutting-plane separation.
    RootLp,
}

/// Runs a standalone feasibility-pump rescue pass on `lp` up to `cap` work units.
///
/// Always projects in [`Mode::Feasibility`] so the pass focuses strictly on integer feasibility,
/// using a private copy of `lp` dropped on return. When `seed` is provided with matching column
/// length, round 0 starts directly from that LP vertex instead of re-solving the level objective.
/// Returns the deterministic work spent.
pub fn rescue<S, A>(
    lp: &lp::NodeLp,
    shared: &mut S,
    context: context::Context<'_, A>,
    objective: &objective::Objective,
    seed: Option<&point::Relaxed>,
    cap: work::Units,
) -> work::Units
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    let mut pump = Pump::new(lp, shared, context, objective, work::Units::new(0));
    let span = tracing::debug_span!(
        "heuristic",
        point = control::Point::Heuristic.name(),
        heuristic = "pump_rescue",
        work = tracing::field::Empty,
        outcome = tracing::field::Empty,
    );
    let _entered = span.enter();
    let (offered, spent, pivots) = pump.pumped_capped(cap, Mode::Feasibility, seed);
    span.record("work", spent.get());
    span.record("outcome", tracing::field::debug(offered));
    pump.shared.record().event(record::Event::Pumped {
        pivots,
        work: spent,
        offered,
    });

    spent
}

// A level's feasibility pump, run once where its root first offers it the turn and only when the
// setup's first-point stages ran there and made no incumbent: on its own copy of the root's LP,
// from the root's point, each round rounds the LP point by propagation, offers the rounded point's
// integer values through the evaluator, and solves the copy for the point of least weighted
// distance from it, first over the binary columns and then over every integer column; a rounding
// that repeats the last flips the columns farthest from the LP point, from 10 to 30 of them as a
// seeded draw says, and one that repeats an earlier one perturbs every column by a seeded draw.
// It stops at the first point that becomes the incumbent, a distance of nothing past the last
// stage, each stage's round cap, the job's stop, or once it has spent its work: a multiple of the
// root LP's work and some grains beyond, over every round. The search's engine is read and never
// changed; the copy is dropped on return, its engine's counts kept apart and charged nothing in
// the limit's tally. Its exact bounds' corrections are priced in each chunk's work, so they size
// the later chunks, count toward its cap and reach the job's clock, and count in the tally.
pub(crate) struct Pump<'p, 'c, S, A> {
    lp: &'p lp::NodeLp,
    shared: &'p mut S,
    context: context::Context<'c, A>,
    objective: &'p objective::Objective,
    rooted: work::Units,
}

impl<'p, 'c, S, A> Pump<'p, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    // The pump's id among the heuristics a level's draws are seeded by.
    const ID: u64 = 13;
    // A distance the LP point keeps below this is none.
    const REACHED: f64 = 1e-6;
    // The fewest pivots a chunk of the copy's solve is given.
    pub(super) const CHUNK: u64 = 64;

    pub(crate) fn new(
        lp: &'p lp::NodeLp,
        shared: &'p mut S,
        context: context::Context<'c, A>,
        objective: &'p objective::Objective,
        rooted: work::Units,
    ) -> Pump<'p, 'c, S, A> {
        Pump {
            lp,
            shared,
            context,
            objective,
            rooted,
        }
    }

    // Whether the level is due its pump: on in the settings, the setup's stages ran there and
    // made no incumbent, and the level is still open with none.
    pub(crate) fn due(context: &context::Context<'c, A>, shared: &S) -> bool {
        context.settings().level.pump.on()
            && shared.start_failed()
            && shared.incumbent().is_none()
            && shared.open()
    }

    // The pump, charged nothing here: the work it took, which the caller charges. Its effort is
    // bounded strictly by work spent so doubling a work limit preserves prefix determinism.
    pub(crate) fn run(mut self) -> (Result<(), invariant::Error>, work::Units) {
        let span = tracing::debug_span!(
            "heuristic",
            point = control::Point::Heuristic.name(),
            heuristic = "pump",
            work = tracing::field::Empty,
            outcome = tracing::field::Empty,
        );
        let _entered = span.enter();
        let (offered, spent, pivots) = self.pumped();
        span.record("work", spent.get());
        span.record("outcome", tracing::field::debug(offered));
        self.shared.record().event(record::Event::Pumped {
            pivots,
            work: spent,
            offered,
        });

        (Ok(()), spent)
    }

    // The copy's engine work so far, as the run counts it apart, and its exact bounds'
    // corrections.
    pub(super) fn kept(projection: &projection::Projection) -> (tally::Apart, tally::Corrected) {
        projection.kept()
    }

    // The rounds: how the last point offered was taken, the work and the pivots they took.
    fn pumped(&mut self) -> (Option<shared::Offered>, work::Units, u64) {
        let settings = self.context.settings().level.pump;
        let grain = self.context.grain().units();
        let cap = cap_units(self.rooted, settings, grain);

        self.pumped_capped(cap, settings.mode, None)
    }

    fn pumped_capped(
        &mut self,
        cap: work::Units,
        mode: Mode,
        seed: Option<&point::Relaxed>,
    ) -> (Option<shared::Offered>, work::Units, u64) {
        let since = self.shared.job().map(job::Job::mark);
        let weighted = projection::Weighted::new(self.lp);
        let Some(mut projection) = projection::Projection::build(
            self.lp,
            self.objective.id(),
            weighted.columns(),
            mode == Mode::Objective,
        ) else {
            return (None, work::Units::new(0), 0);
        };
        // Under a limit the copy's engine work, which the run counts whole at its end, is reached
        // after each chunk, so the chunk's check reads it, and only that count takes it back.
        let mut pace = job::Pace::new(
            self.shared.job(),
            control::Point::Heuristic,
            self.context.grain(),
        );
        let pumped = self.rounds(&mut projection, since, (cap, seed), &mut pace);
        // The copy's engine, counted apart over the whole run and charged nothing in the tally; its
        // exact bounds' corrections, which its chunks' work already prices, are counted there with
        // every engine's.
        let (kept, corrected) = Pump::<S, A>::kept(&projection);
        if kept != tally::Apart::default() || corrected != tally::Corrected::default() {
            let counted = tally::Tally::apart(kept).add(tally::Tally::corrected(corrected));
            self.shared.record().count(counted);
            pace.settle(counted);
        }

        pumped
    }

    // The rounds on the built copy, from its first point on, under the work cap.
    fn rounds(
        &mut self,
        projection: &mut projection::Projection,
        since: Option<work::Units>,
        (cap, seed): (work::Units, Option<&point::Relaxed>),
        pace: &mut job::Pace,
    ) -> (Option<shared::Offered>, work::Units, u64) {
        let settings = self.context.settings().level.pump;
        let weights = self.context.weights();
        let grain = self.context.grain().units();
        let columns = u64::from(projection.engine().model().columns());
        let rows = u64::from(projection.engine().model().rows());
        let built = projection
            .nonzeros()
            .saturating_add(rows)
            .saturating_add(columns);
        self.shared.count(tally::Tally::scan(built));
        let mut spent = weights.scan(built);
        let Some(boxes) = boxes::Boxes::read(self.lp, &[]) else {
            return (None, spent, 0);
        };
        let problem = self.lp.formulation().problem();
        let reading = |spent: work::Units| {
            // The entries the rest of the work buys at the propagation's weight.
            cap.less(spent)
                .get()
                .saturating_mul(64)
                .checked_div(u64::from(weights.propagation_per_64.max(1)))
                .unwrap_or(u64::MAX)
        };
        let (mut rounding, mut touched) =
            match rounding::Rounding::new(problem, &boxes, reading(spent)) {
                Ok(rounding) => {
                    let init = rounding.touched();
                    spent = spent.add(weights.propagation(init));
                    self.shared.count(tally::Tally::propagation(init));

                    (rounding, init)
                }
                Err(init) => {
                    spent = spent.add(weights.propagation(init));
                    self.shared.count(tally::Tally::propagation(init));

                    return (None, spent, 0);
                }
            };
        let slots: Vec<usize> = projection
            .distances()
            .iter()
            .map(projection::Distance::slot)
            .collect();
        let along = |point: &[f64]| -> Vec<f64> {
            slots
                .iter()
                .map(|slot| point.get(*slot).copied().unwrap_or(0.0))
                .collect()
        };
        let draw = draw::Draw::seeded(&[
            u64::from(self.shared.level().id().get()),
            u64::try_from(self.shared.held().len()).unwrap_or(u64::MAX),
            Pump::<S, A>::ID,
        ]);
        let mut cycle = rounding::Cycle::new(draw, settings.flips);
        let mut stage = rounding::Stage::first(projection);
        let mut pivots_total = 0_u64;
        let mut offered = None;
        let mut tried: BTreeSet<Vec<i64>> = BTreeSet::new();
        let mut per_pivot = weights.scan(columns.saturating_add(rows).saturating_add(built));
        // The root's point, from the caller's seed when provided, or read from the search's engine
        // where it still stands at its last solve; else the copy solves the level's own objective.
        let mut point: Option<Vec<f64>> = seed
            .and_then(|given| {
                (0..problem.columns().len())
                    .map(|slot| {
                        u32::try_from(slot)
                            .ok()
                            .and_then(|id| given.value(column::Id::new(id)))
                    })
                    .collect()
            })
            .or_else(|| self.vertex());
        if point.is_none() {
            let level = projection.level();
            let (solved, took, made) = Pump::<S, A>::solve(
                projection,
                Some(level),
                (cap.less(spent), per_pivot, grain),
                weights,
                (self.shared.job(), &mut *pace),
            );
            spent = spent.add(took);
            pivots_total = pivots_total.saturating_add(made);
            point = solved;
        }
        let Some(mut point) = point else {
            return (None, spent, pivots_total);
        };
        let integer_cols: Vec<(usize, i64, i64)> = problem
            .columns()
            .iter()
            .filter(|(_, col)| col.integrality() == column::Integrality::Integer)
            .filter_map(|(id, col)| {
                let boxed = boxes.problem_column(id)?;
                let lower = col.bounds().lower().max(boxed.lower());
                let upper = col.bounds().upper().min(boxed.upper());
                Some((id.slot(), lower, upper))
            })
            .collect();
        let integer_slots: Vec<usize> = integer_cols.iter().map(|&(slot, ..)| slot).collect();
        let continuous_slots: Vec<usize> = problem
            .columns()
            .iter()
            .filter(|(_, col)| col.integrality() == column::Integrality::Continuous)
            .map(|(id, _)| id.slot())
            .collect();
        let pure_integer_rows: Vec<_> = problem
            .rows()
            .iter()
            .filter(|(_, row)| {
                row.terms().iter().all(|(col, _)| {
                    problem
                        .columns()
                        .get(*col)
                        .is_some_and(|listed| listed.integrality() == column::Integrality::Integer)
                })
            })
            .map(|(_, row)| row)
            .collect();
        let pure_integer_broken = |values: &[i64]| -> Option<usize> {
            let cols_ok = integer_cols.iter().all(|&(slot, lower, upper)| {
                values
                    .get(slot)
                    .is_some_and(|&val| lower <= val && val <= upper)
            });
            if !cols_ok {
                return None;
            }
            let broken = pure_integer_rows
                .iter()
                .filter(|row| {
                    let activity = row.terms().iter().try_fold(0_i128, |sum, (col, coeff)| {
                        let val = values.get(col.slot()).copied()?;
                        sum.checked_add(i128::from(*coeff).checked_mul(i128::from(val))?)
                    });
                    !activity.is_some_and(|act| match row.range() {
                        engine_row::Range::AtMost(upper) => act <= i128::from(upper),
                        engine_row::Range::AtLeast(lower) => act >= i128::from(lower),
                        engine_row::Range::Between(between) => {
                            i128::from(between.lower()) <= act && act <= i128::from(between.upper())
                        }
                        engine_row::Range::Equal(target) => act == i128::from(target),
                    })
                })
                .count();

            Some(broken)
        };
        let integer_key = |values: &[i64]| -> Vec<i64> {
            integer_cols
                .iter()
                .map(|&(slot, ..)| values.get(slot).copied().unwrap_or(0))
                .collect()
        };

        let first = stage;
        let fade_len = projection.fade_rounds();
        let mut rounds = 0_u32;
        let mut stall_rounds = 0_u32;
        let mut best_dist: Option<f64> = None;
        let mut best_near: Option<(usize, Vec<i64>)> = None;
        loop {
            if spent >= cap || self.stopped(since, spent) {
                break;
            }
            let (rounded, _) =
                rounding.round(&point, rounding.touched().saturating_add(reading(spent)));
            let now = rounding.touched();
            spent = spent.add(weights.propagation(now.saturating_sub(touched)));
            self.shared
                .count(tally::Tally::propagation(now.saturating_sub(touched)));
            touched = now;
            if let Some(broken) = pure_integer_broken(&rounded) {
                if broken == 0 && tried.insert(integer_key(&rounded)) {
                    let candidate = if continuous_slots.is_empty() {
                        Some(candidate::Candidate::Integral(point::Point::new(
                            rounded.clone(),
                        )))
                    } else {
                        let (comp, comp_work, comp_pivots) = projection.complete_continuous(
                            &rounded,
                            &integer_slots,
                            &continuous_slots,
                            weights,
                        );
                        spent = spent.add(comp_work);
                        pivots_total = pivots_total.saturating_add(comp_pivots);
                        match comp {
                            projection::ContinuousCompletion::Infeasible => None,
                            projection::ContinuousCompletion::FeasibleComplete(full) => {
                                Some(candidate::Candidate::Complete(point::Point::new(full)))
                            }
                            projection::ContinuousCompletion::FeasibleIntegral => Some(
                                candidate::Candidate::Integral(point::Point::new(rounded.clone())),
                            ),
                        }
                    };
                    if let Some(cand) = candidate {
                        let (taken, accepting) = self.offer_candidate(cand);
                        spent = spent.add(accepting);
                        offered = Some(taken);
                        if taken == shared::Offered::Improved {
                            break;
                        }
                    }
                } else if broken > 0
                    && broken <= 64
                    && best_near.as_ref().is_none_or(|(best, _)| broken < *best)
                {
                    best_near = Some((broken, rounded.clone()));
                }
            }
            let at = along(&point);
            let targets: Vec<i64> = slots
                .iter()
                .map(|slot| rounded.get(*slot).copied().unwrap_or(0))
                .collect();
            let targets = cycle.next(projection, stage, (&at, targets));
            let fade_round = (stage == first)
                .then(|| {
                    usize::try_from(rounds)
                        .ok()
                        .filter(|round| *round < fade_len)
                })
                .flatten();
            let (aimed_ok, aim_work) = projection.aim(stage, fade_round, &targets, weights);
            spent = spent.add(aim_work);
            if !aimed_ok {
                break;
            }
            let (solved, took, made) = Pump::<S, A>::solve(
                projection,
                None,
                (cap.less(spent), per_pivot, grain),
                weights,
                (self.shared.job(), &mut *pace),
            );
            spent = spent.add(took);
            pivots_total = pivots_total.saturating_add(made);
            if let Some(each) = took.get().checked_div(made) {
                per_pivot = work::Units::new(each.max(1));
            }
            let Some(solved) = solved else {
                break;
            };
            point = solved;
            rounds = rounds.saturating_add(1);
            let distance = stage.distance(projection, &along(&point), &targets);
            let reached = distance <= Pump::<S, A>::REACHED;
            if best_dist.is_none_or(|best| distance < best * 0.9) {
                best_dist = Some(distance);
                stall_rounds = 0;
            } else {
                stall_rounds = stall_rounds.saturating_add(1);
            }
            let advance =
                reached || rounds >= stage.rounds(settings) || stall_rounds >= stage.stall_cap();
            if !advance {
                continue;
            }
            match stage.next(projection) {
                Some(next) => {
                    stage = next;
                    rounds = 0;
                    stall_rounds = 0;
                    best_dist = None;
                    cycle.clear();
                }
                // The last stage reached its distance: one more rounding offers its point.
                None if reached => {
                    let (rounded, _) =
                        rounding.round(&point, rounding.touched().saturating_add(reading(spent)));
                    if pure_integer_broken(&rounded) == Some(0)
                        && tried.insert(integer_key(&rounded))
                    {
                        let candidate = if continuous_slots.is_empty() {
                            Some(candidate::Candidate::Integral(point::Point::new(rounded)))
                        } else {
                            let (comp, comp_work, comp_pivots) = projection.complete_continuous(
                                &rounded,
                                &integer_slots,
                                &continuous_slots,
                                weights,
                            );
                            spent = spent.add(comp_work);
                            pivots_total = pivots_total.saturating_add(comp_pivots);
                            match comp {
                                projection::ContinuousCompletion::Infeasible => None,
                                projection::ContinuousCompletion::FeasibleComplete(full) => {
                                    Some(candidate::Candidate::Complete(point::Point::new(full)))
                                }
                                projection::ContinuousCompletion::FeasibleIntegral => {
                                    Some(candidate::Candidate::Integral(point::Point::new(rounded)))
                                }
                            }
                        };
                        if let Some(cand) = candidate {
                            let (taken, accepting) = self.offer_candidate(cand);
                            spent = spent.add(accepting);
                            offered = Some(taken);
                        }
                    }
                    break;
                }
                None => break,
            }
        }
        if offered != Some(shared::Offered::Improved)
            && self.shared.incumbent().is_none()
            && self.shared.open()
            && spent < cap
            && !self.stopped(since, spent)
            && let Some((_, near_seed)) = best_near
        {
            let full_bounds: Vec<(i64, i64)> = problem
                .columns()
                .iter()
                .map(|(id, col)| {
                    boxes.problem_column(id).map_or(
                        (col.bounds().lower(), col.bounds().upper()),
                        |boxed| {
                            (
                                col.bounds().lower().max(boxed.lower()),
                                col.bounds().upper().min(boxed.upper()),
                            )
                        },
                    )
                })
                .collect();
            let cap_entries = cap
                .less(spent)
                .get()
                .saturating_mul(64)
                .checked_div(u64::from(weights.polish_per_64.max(1)))
                .unwrap_or(u64::MAX);
            let repair_units = cap
                .less(spent)
                .min(work::Units::new(grain.get().saturating_mul(16)));
            let entry_cap = repair_units
                .get()
                .saturating_mul(64)
                .checked_div(u64::from(weights.polish_per_64.max(1)))
                .unwrap_or(u64::MAX)
                .clamp(64_000, 1_000_000)
                .min(cap_entries);
            if entry_cap > 0 {
                let rows = Arc::new(first::rows::Rows::with_bounds(problem, &full_bounds, &[]));
                let limits = jump::Limits {
                    sample: 25,
                    idle: (entry_cap / 3).max(16_000),
                    total: entry_cap,
                    weight_cap: 1 << 20,
                };
                let seed_words = [
                    0x5055_4d50_5250_0001_u64,
                    u64::from(self.shared.level().id().get()),
                    u64::try_from(self.shared.held().len()).unwrap_or(u64::MAX),
                ];
                let mut walker = jump::Jump::seeded(
                    rows,
                    heur::Id::new(16),
                    (limits, draw::Draw::seeded(&seed_words)),
                    (grain, weights),
                    &near_seed,
                );
                let mut repair_spent = spent;
                let mut pace = job::Pace::new(
                    self.shared.job(),
                    control::Point::Heuristic,
                    work::Grain::new(grain, grain),
                );
                let (repaired, broken, read) = walker.run_paced(|delta| {
                    let delta_work = weights.polish(delta);
                    repair_spent = repair_spent.add(delta_work);
                    pace.meter(
                        tally::Tally::polished(delta).add(tally::Tally::charged(delta_work)),
                    );
                    pace.did() != job::Verdict::Go || self.stopped(since, repair_spent)
                });
                drop(pace);
                if read > 0 {
                    self.shared.count(tally::Tally::polished(read));
                    spent = spent.add(weights.polish(read));
                }
                if let Some(found) = repaired
                    && broken == 0
                    && pure_integer_broken(found.values()) == Some(0)
                {
                    let cand = if continuous_slots.is_empty() {
                        Some(candidate::Candidate::Integral(found))
                    } else {
                        let (comp, comp_work, comp_pivots) = projection.complete_continuous(
                            found.values(),
                            &integer_slots,
                            &continuous_slots,
                            weights,
                        );
                        spent = spent.add(comp_work);
                        pivots_total = pivots_total.saturating_add(comp_pivots);
                        match comp {
                            projection::ContinuousCompletion::Infeasible => None,
                            projection::ContinuousCompletion::FeasibleComplete(full) => {
                                Some(candidate::Candidate::Complete(point::Point::new(full)))
                            }
                            projection::ContinuousCompletion::FeasibleIntegral => {
                                Some(candidate::Candidate::Integral(found))
                            }
                        }
                    };
                    if let Some(cand) = cand {
                        let (taken, accepting) = self.offer_candidate(cand);
                        spent = spent.add(accepting);
                        offered = Some(taken);
                    }
                }
            }
        }
        let now = rounding.touched();
        spent = spent.add(weights.propagation(now.saturating_sub(touched)));
        self.shared
            .count(tally::Tally::propagation(now.saturating_sub(touched)));

        (offered, spent, pivots_total)
    }
}

// Whether a level's root still owes its pump the turn, or has given it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Turn {
    Owed,
    Given,
}
