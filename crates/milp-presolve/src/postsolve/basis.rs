//! Simplex basis transfer from an original relaxation onto its presolved one.
//!
//! [`ProblemBasis`] keeps statuses by problem column and constraint, where crushing is a pure
//! renaming that composes. [`LpBasis`] then settles them on one lowered relaxation, whose basic
//! count must equal its row count.

use milp_core::{invariant, problem};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, direct};

/// Range of steepest-edge weights a basis snapshot accepts.
const WEIGHT_FLOOR: f64 = 1e-4;
const WEIGHT_CEILING: f64 = f64::from_bits(0x7E70_0000_0000_0000);
/// Weight of a variable that was not basic: the exact norm of a logical in a slack basis.
const UNIT_WEIGHT: f64 = 1.0;

/// Basis statuses, and optional pricing weights, by problem column and constraint.
///
/// Constraints without a relaxation row (indicators and empty rows) read as basic.
#[derive(Clone, Debug, PartialEq)]
pub struct ProblemBasis {
    statuses: Slots<basis::BasisStatus>,
    weights: Option<Slots<f64>>,
}

/// One value per column and one per constraint.
#[derive(Clone, Debug, PartialEq)]
struct Slots<T> {
    cols: Vec<T>,
    rows: Vec<T>,
}

impl ProblemBasis {
    /// Reads `state`, taken on the relaxation `lowered` of `model`, into problem coordinates.
    ///
    /// Dynamic cut rows belong to no constraint and are dropped with their weights. Fails when
    /// `state`, `model`, and `lowered` disagree on columns or base rows.
    pub fn capture(
        state: &basis::BasisState,
        model: &model::Model,
        lowered: &direct::LoweredModel,
    ) -> Result<Self, invariant::Error> {
        let layout = Layout::of(model, lowered)?;
        let base_rows = if state.cut_refs.is_empty() {
            usize::try_from(state.snapshot.base_rows()).ok()
        } else {
            state.rows().checked_sub(state.cut_refs.len())
        };
        if usize::try_from(state.snapshot.columns()).ok() != Some(layout.cols.len())
            || base_rows != Some(layout.lp_rows)
        {
            return Err(invariant::Error::new(&"postsolve::basis::capture_shape"));
        }

        let missing = || invariant::Error::new(&"postsolve::basis::missing_status");
        let cols = model
            .columns()
            .iter()
            .map(|spec| {
                state
                    .column_basis_status(lowered, spec.id)
                    .ok_or_else(missing)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Statuses read by linear row slot, so cardinality rows are listed after the linear ones.
        let mut listed = lowered.clone();
        listed
            .linear_row_map
            .extend_from_slice(&lowered.card_row_map);
        let rows = constraint_ids(model)?
            .zip(&layout.rows)
            .map(|(id, lp_slot)| {
                let slot = match model.constraint_slot(id) {
                    Some(model::ConstraintSlot::Linear(slot)) if lp_slot.is_some() => slot,
                    Some(model::ConstraintSlot::Cardinality(slot)) if lp_slot.is_some() => {
                        slot.saturating_add(lowered.linear_row_map.len())
                    }
                    _ => return Ok(basis::BasisStatus::Basic),
                };
                state
                    .linear_row_basis_status(&listed, slot)
                    .ok_or_else(missing)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let statuses = Slots { cols, rows };

        let weights = match state.snapshot.carried_weights() {
            Some(carried) => Some(layout.spread_weights(&statuses, carried, state.rows())?),
            None => None,
        };
        Ok(Self { statuses, weights })
    }

    /// Status of every column, by column identifier.
    #[must_use]
    pub fn columns(&self) -> &[basis::BasisStatus] {
        &self.statuses.cols
    }

    /// Status of every constraint's logical, by constraint identifier.
    #[must_use]
    pub fn constraints(&self) -> &[basis::BasisStatus] {
        &self.statuses.rows
    }

    /// Returns `true` when pricing weights are carried.
    #[must_use]
    pub const fn has_weights(&self) -> bool {
        self.weights.is_some()
    }

    /// Settles this basis on the relaxation `lowered` of `model`.
    ///
    /// Basic columns without a tight row and tight rows without a basic column are structurally
    /// dependent and swapped out first. What still separates the basic count from the row count
    /// is then demoted or promoted in index order. A nonsingular basis is kept as it is. Any
    /// singularity left after settling is for the engine to repair on load.
    ///
    /// Fails when `model` or `lowered` has another shape than this basis.
    pub fn lower(
        &self,
        model: &model::Model,
        lowered: &direct::LoweredModel,
    ) -> Result<LpBasis, invariant::Error> {
        let layout = Layout::of(model, lowered)?;
        if self.statuses.cols.len() != layout.cols.len()
            || self.statuses.rows.len() != layout.rows.len()
        {
            return Err(invariant::Error::new(&"postsolve::basis::lower_shape"));
        }

        let mut settling = Settling {
            model,
            layout: &layout,
            statuses: self.statuses.clone(),
            touched: 0,
        };
        settling.swap_out_dependent()?;
        settling.balance()?;

        let statuses = layout.gather(&settling.statuses)?;
        let weights = match &self.weights {
            Some(weights) => Some(
                layout
                    .gather(weights)?
                    .into_iter()
                    .zip(&statuses)
                    .filter(|(_, status)| status.is_basic())
                    .map(|(weight, _)| accepted_weight(weight))
                    .collect(),
            ),
            None => None,
        };
        Ok(LpBasis {
            columns: layout.cols.len(),
            statuses,
            weights,
            touched: settling.touched,
        })
    }
}

/// A basis in the variable order of one lowered relaxation: every column, then every row logical.
///
/// Exactly as many entries are basic as the relaxation has rows.
#[derive(Clone, Debug, PartialEq)]
pub struct LpBasis {
    columns: usize,
    statuses: Vec<basis::BasisStatus>,
    weights: Option<Vec<f64>>,
    touched: u64,
}

impl LpBasis {
    /// Status of every column followed by every row logical.
    #[must_use]
    pub fn statuses(&self) -> &[basis::BasisStatus] {
        &self.statuses
    }

    /// Number of columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Number of rows, which is also the number of basic entries.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.statuses.len().saturating_sub(self.columns)
    }

    /// Pricing weight of every basic entry in variable order, if carried.
    ///
    /// Presolve changes the basis matrix, so these are estimates and never exact norms. A start
    /// without them is weighed afresh, which costs more up front but tends to pivot less.
    #[must_use]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Matrix entries read while settling, for the caller to charge beside the variable count.
    #[must_use]
    pub const fn touched(&self) -> u64 {
        self.touched
    }
}

impl super::ForwardMap {
    /// Renames `original` onto the reduced problem.
    ///
    /// Survivors keep their status and weight, eliminated and absorbed ones are dropped, and
    /// synthesized constraints start basic. A merged column keeps its representative's status.
    /// Composes exactly: crushing through two maps equals crushing through their composition.
    /// Fails when `original` does not have this map's original shape.
    pub fn crush_basis(&self, original: &ProblemBasis) -> Result<ProblemBasis, invariant::Error> {
        let statuses = Slots {
            cols: self.carry_cols(&original.statuses.cols, basis::BasisStatus::Lower)?,
            rows: self.carry_rows(&original.statuses.rows, basis::BasisStatus::Basic)?,
        };
        let weights = match &original.weights {
            Some(weights) => Some(Slots {
                cols: self.carry_cols(&weights.cols, UNIT_WEIGHT)?,
                rows: self.carry_rows(&weights.rows, UNIT_WEIGHT)?,
            }),
            None => None,
        };
        Ok(ProblemBasis { statuses, weights })
    }
}

/// Position of every column and constraint among the variables of a lowered relaxation.
struct Layout {
    cols: Vec<usize>,
    rows: Vec<Option<usize>>,
    lp_rows: usize,
}

impl Layout {
    fn of(model: &model::Model, lowered: &direct::LoweredModel) -> Result<Self, invariant::Error> {
        let shape = || invariant::Error::new(&"postsolve::basis::lowering_shape");
        let lp_cols = usize::try_from(lowered.simplex_model.columns()).map_err(|_| shape())?;
        let lp_rows = usize::try_from(lowered.simplex_model.rows()).map_err(|_| shape())?;
        if lowered.col_map.len() != model.num_cols()
            || lowered.linear_row_map.len() != model.num_linear()
            || lowered.card_row_map.len() != model.num_cardinalities()
        {
            return Err(shape());
        }

        let cols = lowered
            .col_map
            .iter()
            .map(|id| usize::try_from(id.get()).map_err(|_| shape()))
            .collect::<Result<Vec<_>, _>>()?;
        let rows = constraint_ids(model)?
            .map(|id| {
                let row = match model.constraint_slot(id).ok_or_else(shape)? {
                    model::ConstraintSlot::Linear(slot) => lowered.linear_row_map.get(slot),
                    model::ConstraintSlot::Cardinality(slot) => lowered.card_row_map.get(slot),
                    model::ConstraintSlot::Indicator(_) => return Ok(None),
                };
                row.ok_or_else(shape)?
                    .map(|row| {
                        usize::try_from(row.get())
                            .ok()
                            .and_then(|row| lp_cols.checked_add(row))
                            .ok_or_else(shape)
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut hit = vec![false; lp_cols.saturating_add(lp_rows)];
        for &slot in cols.iter().chain(rows.iter().flatten()) {
            if std::mem::replace(hit.get_mut(slot).ok_or_else(shape)?, true) {
                return Err(shape());
            }
        }
        if cols.len() != lp_cols || hit.contains(&false) {
            return Err(shape());
        }
        Ok(Self {
            cols,
            rows,
            lp_rows,
        })
    }

    /// Lists `slots` in variable order, without the constraints that have no row.
    fn gather<T: Copy>(&self, slots: &Slots<T>) -> Result<Vec<T>, invariant::Error> {
        let vars = self.cols.len().saturating_add(self.lp_rows);
        let mut out = vec![None; vars];
        let rows = self.rows.iter().zip(&slots.rows);
        let placed = self
            .cols
            .iter()
            .zip(&slots.cols)
            .chain(rows.filter_map(|(slot, value)| slot.as_ref().map(|slot| (slot, value))));
        for (&slot, &value) in placed {
            if let Some(entry) = out.get_mut(slot) {
                *entry = Some(value);
            }
        }
        out.into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invariant::Error::new(&"postsolve::basis::unplaced_variable"))
    }

    /// Hands each basic variable its weight from `carried`, which lists one per basic variable in
    /// variable order, those of dropped cut rows last.
    fn spread_weights(
        &self,
        statuses: &Slots<basis::BasisStatus>,
        carried: &[f64],
        rows: usize,
    ) -> Result<Slots<f64>, invariant::Error> {
        let count = || invariant::Error::new(&"postsolve::basis::weight_count");
        if carried.len() != rows {
            return Err(count());
        }
        let mut next = carried.iter().copied();
        let by_var = self
            .gather(statuses)?
            .into_iter()
            .map(|status| {
                if status.is_basic() {
                    next.next().ok_or_else(count)
                } else {
                    Ok(UNIT_WEIGHT)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let read = |slot: usize| by_var.get(slot).copied().ok_or_else(count);
        Ok(Slots {
            cols: self
                .cols
                .iter()
                .map(|&slot| read(slot))
                .collect::<Result<_, _>>()?,
            rows: self
                .rows
                .iter()
                .map(|slot| slot.map_or(Ok(UNIT_WEIGHT), read))
                .collect::<Result<_, _>>()?,
        })
    }
}

/// Statuses on their way to a balanced basis of `model`.
struct Settling<'a> {
    model: &'a model::Model,
    layout: &'a Layout,
    statuses: Slots<basis::BasisStatus>,
    touched: u64,
}

impl Settling<'_> {
    /// Demotes basic columns that meet no tight row, then relaxes tight rows without a basic
    /// column. A nonsingular basis has neither.
    fn swap_out_dependent(&mut self) -> Result<(), invariant::Error> {
        for (slot, spec) in self.model.columns().iter().enumerate() {
            if self.is_basic_col(slot) && !self.meets_tight_row(spec.id) {
                self.demote_col(slot);
            }
        }
        for (slot, id) in constraint_ids(self.model)?.enumerate() {
            if self.is_tight_row(slot) && !self.meets_basic_col(id) {
                self.set_row(slot, basis::BasisStatus::Basic);
            }
        }
        Ok(())
    }

    fn balance(&mut self) -> Result<(), invariant::Error> {
        let basic_cols = self.statuses.cols.iter().filter(|s| s.is_basic()).count();
        let tight_rows = (0..self.layout.rows.len())
            .filter(|&slot| self.is_tight_row(slot))
            .count();

        let mut excess = basic_cols.saturating_sub(tight_rows);
        for fixed in [true, false] {
            for (slot, spec) in self.model.columns().iter().enumerate() {
                if excess > 0
                    && self.is_basic_col(slot)
                    && (!fixed || (spec.lower == spec.upper && !spec.lower.is_free()))
                {
                    self.demote_col(slot);
                    excess = excess.saturating_sub(1);
                }
            }
        }

        // An equality's logical is fixed, so it enters only when no inequality is left.
        let mut deficit = tight_rows.saturating_sub(basic_cols);
        for equality in [false, true] {
            for (slot, id) in constraint_ids(self.model)?.enumerate() {
                if deficit > 0
                    && self.is_tight_row(slot)
                    && (equality || !is_equality(self.model, id))
                {
                    self.set_row(slot, basis::BasisStatus::Basic);
                    deficit = deficit.saturating_sub(1);
                }
            }
        }
        if excess == 0 && deficit == 0 {
            Ok(())
        } else {
            Err(invariant::Error::new(&"postsolve::basis::unbalanced"))
        }
    }

    fn is_basic_col(&self, slot: usize) -> bool {
        self.statuses.cols.get(slot).is_some_and(|s| s.is_basic())
    }

    fn is_tight_row(&self, slot: usize) -> bool {
        self.layout.rows.get(slot).is_some_and(Option::is_some)
            && self.statuses.rows.get(slot).is_some_and(|s| !s.is_basic())
    }

    fn meets_tight_row(&mut self, col: problem::column::Id) -> bool {
        let model = self.model;
        let linear = model
            .col_linear_entries(col)
            .iter()
            .filter_map(|entry| model.linear_rows().get(entry.row_slot).map(|row| row.id));
        let cards = model
            .col_cardinality_slots(col)
            .iter()
            .filter_map(|&slot| model.cardinalities().get(slot).map(|card| card.id));
        linear.chain(cards).any(|id| {
            self.touched = self.touched.saturating_add(1);
            self.is_tight_row(id.slot())
        })
    }

    fn meets_basic_col(&mut self, row: problem::constraint::Id) -> bool {
        let model = self.model;
        let (terms, members) = match model.constraint_slot(row) {
            Some(model::ConstraintSlot::Linear(slot)) => (model.linear_terms(slot), [].as_slice()),
            Some(model::ConstraintSlot::Cardinality(slot)) => {
                ([].as_slice(), model.cardinality_columns(slot))
            }
            _ => return false,
        };
        let mut cols = terms
            .iter()
            .map(|term| term.column)
            .chain(members.iter().copied());
        cols.any(|col| {
            self.touched = self.touched.saturating_add(1);
            self.is_basic_col(col.slot())
        })
    }

    fn demote_col(&mut self, slot: usize) {
        if let (Some(status), Some(spec)) = (
            self.statuses.cols.get_mut(slot),
            self.model.columns().get(slot),
        ) {
            *status = if spec.lower.is_free() && !spec.upper.is_free() {
                basis::BasisStatus::Upper
            } else {
                basis::BasisStatus::Lower
            };
        }
    }

    fn set_row(&mut self, slot: usize, to: basis::BasisStatus) {
        if let Some(status) = self.statuses.rows.get_mut(slot) {
            *status = to;
        }
    }
}

fn constraint_ids(
    model: &model::Model,
) -> Result<impl Iterator<Item = problem::constraint::Id> + use<>, invariant::Error> {
    let count = model
        .num_linear()
        .saturating_add(model.num_indicators())
        .saturating_add(model.num_cardinalities());
    let count = u32::try_from(count)
        .map_err(|_| invariant::Error::new(&"postsolve::basis::constraint_count"))?;
    Ok((0..count).map(problem::constraint::Id::new))
}

fn is_equality(model: &model::Model, row: problem::constraint::Id) -> bool {
    let range = match model.constraint_slot(row) {
        Some(model::ConstraintSlot::Linear(slot)) => {
            model.linear_rows().get(slot).map(|row| row.range)
        }
        Some(model::ConstraintSlot::Cardinality(slot)) => model
            .cardinalities()
            .get(slot)
            .map(|card| card.sense.to_domain_range(card.rhs)),
        _ => None,
    };
    range.is_some_and(|range| {
        let (lower, upper) = range.bounds();
        lower.is_some() && lower == upper
    })
}

fn accepted_weight(weight: f64) -> f64 {
    if weight.is_finite() {
        weight.clamp(WEIGHT_FLOOR, WEIGHT_CEILING)
    } else {
        UNIT_WEIGHT
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, row_origin};
    use milp_model::kernel::model;
    use milp_model::lp_bridge::{basis, direct, session};
    use milp_model::policy;

    use crate::postsolve;

    const BASIC: basis::BasisStatus = basis::BasisStatus::Basic;
    const LOWER: basis::BasisStatus = basis::BasisStatus::Lower;
    const UPPER: basis::BasisStatus = basis::BasisStatus::Upper;

    type Row<'a> = (&'a [(u32, i64)], domain::Range);

    struct Relaxation {
        model: model::Model,
        lowered: direct::LoweredModel,
    }

    fn relaxation(
        cols: &[(problem::column::Side, problem::column::Side)],
        rows: &[Row<'_>],
    ) -> Relaxation {
        let mut b = problem::builder::Builder::new();
        for &(lower, upper) in cols {
            let column = problem::column::Column::sided(
                lower,
                upper,
                problem::column::Integrality::Continuous,
            )
            .expect("column");
            b.add_column(column).expect("add column");
        }
        for (tag, &(terms, range)) in (0_u32..).zip(rows) {
            let terms: Vec<_> = terms
                .iter()
                .map(|&(col, a)| (problem::column::Id::new(col), a))
                .collect();
            b.add_linear_domain(terms, range, origin(tag)).expect("row");
        }
        let model = model::Model::from_problem(&b.build().expect("problem")).expect("model");
        let lowered = direct::lower_kernel_model(&model).expect("lowered");
        Relaxation { model, lowered }
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    fn finite(lower: i64, upper: i64) -> (problem::column::Side, problem::column::Side) {
        (
            problem::column::Side::Finite(lower),
            problem::column::Side::Finite(upper),
        )
    }

    fn image(
        cols: &[basis::BasisStatus],
        rows: &[basis::BasisStatus],
        weights: Option<(&[f64], &[f64])>,
    ) -> postsolve::ProblemBasis {
        postsolve::ProblemBasis {
            statuses: super::Slots {
                cols: cols.to_vec(),
                rows: rows.to_vec(),
            },
            weights: weights.map(|(cols, rows)| super::Slots {
                cols: cols.to_vec(),
                rows: rows.to_vec(),
            }),
        }
    }

    fn settled(at: &Relaxation, from: &postsolve::ProblemBasis) -> Vec<basis::BasisStatus> {
        from.lower(&at.model, &at.lowered)
            .expect("lower")
            .statuses()
            .to_vec()
    }

    #[test]
    fn dependent_columns_and_rows_swap_out_before_the_rest() {
        let at = relaxation(
            &[finite(0, 4), finite(0, 4), finite(0, 4)],
            &[
                (&[(0, 1), (1, 1)], domain::Range::AtMost(5)),
                (&[(2, 1), (1, 1)], domain::Range::AtMost(5)),
            ],
        );
        // Column 2 meets only the slack row 1, so it leaves although column 0 comes first.
        let from = image(&[BASIC, LOWER, BASIC], &[UPPER, BASIC], None);
        assert_eq!(settled(&at, &from), [BASIC, LOWER, LOWER, UPPER, BASIC]);
        // Row 0 meets no basic column, so it is relaxed although row 1 would also do.
        let from = image(&[LOWER, LOWER, BASIC], &[UPPER, UPPER], None);
        assert_eq!(settled(&at, &from), [LOWER, LOWER, BASIC, BASIC, UPPER]);
    }

    #[test]
    fn excess_leaves_from_fixed_columns_first() {
        let at = relaxation(
            &[finite(0, 4), finite(2, 2)],
            &[(&[(0, 1), (1, 1)], domain::Range::AtMost(5))],
        );
        let from = image(&[BASIC, BASIC], &[UPPER], None);
        assert_eq!(settled(&at, &from), [BASIC, LOWER, UPPER]);
    }

    #[test]
    fn a_deficit_relaxes_inequalities_before_equalities() {
        let at = relaxation(
            &[finite(0, 4), finite(0, 4)],
            &[
                (&[(0, 1), (1, 1)], domain::Range::Equal(5)),
                (&[(0, 1), (1, 2)], domain::Range::AtMost(6)),
            ],
        );
        let from = image(&[BASIC, LOWER], &[LOWER, UPPER], None);
        assert_eq!(settled(&at, &from), [BASIC, LOWER, LOWER, BASIC]);
    }

    #[test]
    fn a_demoted_column_rests_at_a_finite_side() {
        let free = problem::column::Side::Free;
        let four = problem::column::Side::Finite(4);
        let at = relaxation(
            &[(free, four), (four, free), (free, free)],
            &[(&[(0, 1), (1, 1), (2, 1)], domain::Range::AtMost(5))],
        );
        let from = image(&[BASIC, BASIC, BASIC], &[BASIC], None);
        assert_eq!(settled(&at, &from), [UPPER, LOWER, LOWER, BASIC]);
    }

    #[test]
    fn weights_follow_their_variable_into_the_accepted_range() {
        let at = relaxation(
            &[finite(0, 4), finite(0, 4), finite(0, 4)],
            &[
                (&[(0, 1), (1, 1)], domain::Range::AtMost(5)),
                (&[(1, 1), (2, 1)], domain::Range::AtMost(5)),
                (&[(0, 1), (2, 1)], domain::Range::AtMost(5)),
            ],
        );
        let from = image(
            &[BASIC, BASIC, LOWER],
            &[UPPER, UPPER, BASIC],
            Some((&[f64::NAN, 1e-9, 1.0], &[1.0, 1.0, 7.0])),
        );
        let lp = from.lower(&at.model, &at.lowered).expect("lower");
        assert_eq!(lp.weights(), Some([1.0, 1e-4, 7.0].as_slice()));
    }

    #[test]
    fn crushing_drops_the_eliminated_and_starts_the_synthesized_basic() {
        let col = problem::column::Id::new;
        let mut reduced = problem::builder::Builder::new();
        let ids: Vec<_> = (0..2)
            .map(|_| reduced.add_binary().expect("binary"))
            .collect();
        for tag in 0..2 {
            reduced
                .add_linear_domain(
                    ids.iter().map(|&id| (id, 1)).collect::<Vec<_>>(),
                    domain::Range::AtMost(1),
                    origin(tag),
                )
                .expect("row");
        }
        let map = postsolve::PostsolveMap {
            orig_cols: 3,
            reduced_cols: 2,
            col_fates: vec![
                postsolve::Fate::Merged {
                    into: col(0),
                    upper: 1,
                },
                postsolve::Fate::Kept(col(0)),
                postsolve::Fate::Kept(col(1)),
            ],
            row_fates: vec![
                postsolve::RowFate::Removed,
                postsolve::RowFate::Kept {
                    constraint: problem::constraint::Id::new(1),
                    constant: 0,
                },
            ],
            reduced_to_orig: vec![col(1), col(2)],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        };
        let fwd = postsolve::Postsolve::from_map(map, Vec::new())
            .with_reduced(&reduced.build().expect("reduced"))
            .forward()
            .expect("forward");
        let from = image(
            &[BASIC, UPPER, BASIC],
            &[LOWER, UPPER],
            Some((&[2.0, 1.0, 3.0], &[1.0, 1.0])),
        );
        let wanted = image(
            &[UPPER, BASIC],
            &[BASIC, UPPER],
            Some((&[1.0, 3.0], &[1.0, 1.0])),
        );
        assert_eq!(fwd.crush_basis(&from).expect("crush"), wanted);
        assert_eq!(
            fwd.crush_basis(&image(&[BASIC, UPPER, BASIC], &[LOWER], None))
                .expect_err("short basis")
                .at(),
            "postsolve::forward::carry_shape"
        );
    }

    #[test]
    fn capture_drops_dynamic_cuts_and_rejects_foreign_states() {
        let at = relaxation(
            &[finite(0, 4), finite(0, 4)],
            &[(&[(0, 1), (1, 1)], domain::Range::AtMost(5))],
        );
        let pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_kernel_model(&at.model, pol).expect("session");
        let ids = [0, 1].map(problem::column::Id::new);
        for rhs in [6, 7] {
            let cut = lp
                .append_global_integer_row(&ids.map(|id| (id, 2)), domain::Range::AtMost(rhs))
                .expect("cut");
            if rhs == 7 {
                lp.set_dynamic_cut_ref(cut, row_origin::RowRef::Pool(row_origin::PoolRef::new(3)));
            }
        }
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        lp.solve(session::LpRequest::from_policy(&pol), None, &mut clk)
            .expect("solve");
        let state = lp.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(state.rows(), 3);
        let image = postsolve::ProblemBasis::capture(&state, &at.model, &at.lowered)
            .expect("cuts are dropped");
        assert_eq!((image.columns().len(), image.constraints().len()), (2, 1));
        let lowered = image.lower(&at.model, &at.lowered).expect("lower");
        assert_eq!((lowered.columns(), lowered.rows()), (2, 1));

        let taller = relaxation(
            &[finite(0, 4), finite(0, 4)],
            &[
                (&[(0, 1), (1, 1)], domain::Range::AtMost(5)),
                (&[(0, 1), (1, 2)], domain::Range::AtMost(5)),
            ],
        );
        let wider = relaxation(
            &[finite(0, 4), finite(0, 4), finite(0, 4)],
            &[(&[(0, 1), (1, 1)], domain::Range::AtMost(5))],
        );
        for other in [&taller, &wider] {
            assert_eq!(
                postsolve::ProblemBasis::capture(&state, &other.model, &other.lowered)
                    .expect_err("foreign state")
                    .at(),
                "postsolve::basis::capture_shape"
            );
            assert_eq!(
                image
                    .lower(&other.model, &other.lowered)
                    .expect_err("foreign relaxation")
                    .at(),
                "postsolve::basis::lower_shape"
            );
            assert_eq!(
                postsolve::ProblemBasis::capture(&state, &at.model, &other.lowered)
                    .expect_err("mixed relaxation")
                    .at(),
                "postsolve::basis::lowering_shape"
            );
        }
    }

    #[test]
    fn malformed_lowerings_and_weights_fail_at_a_named_site() {
        let at = relaxation(
            &[finite(0, 4), finite(0, 4)],
            &[(&[(0, 1), (1, 1)], domain::Range::AtMost(5))],
        );
        let from = image(&[LOWER, LOWER], &[BASIC], None);
        let mut repeated = at.lowered.clone();
        let first = *repeated.col_map.first().expect("column");
        *repeated.col_map.last_mut().expect("column") = first;
        let mut unmapped = at.lowered.clone();
        *unmapped.linear_row_map.first_mut().expect("row") = None;
        for lowered in [&repeated, &unmapped] {
            assert_eq!(
                from.lower(&at.model, lowered).expect_err("malformed").at(),
                "postsolve::basis::lowering_shape"
            );
        }

        let layout = super::Layout::of(&at.model, &at.lowered).expect("layout");
        for (carried, rows) in [([].as_slice(), 0), (&[1.0, 1.0], 1)] {
            assert_eq!(
                layout
                    .spread_weights(&from.statuses, carried, rows)
                    .expect_err("weight count")
                    .at(),
                "postsolve::basis::weight_count"
            );
        }
    }
}
