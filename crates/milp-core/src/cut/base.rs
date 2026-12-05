//! Base-row proposal seam, class-driven default base selection, and linear combination recipes.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve MIPs. Operations Research 49(3):363-371.

use std::collections::BTreeSet;

use milp_simplex::{bound, row};

use crate::control::{tally, work};
use crate::lp::boxes;
use crate::lp::structure::{class, classifier, excess, slots, variable_bound};
use crate::model::{column, problem, row as core_row};

/// Proposes base inequalities as integer combinations of problem rows for cut separation.
///
/// A source only proposes recipes: the cut layer rebuilds every [`BaseRecipe`] exactly from the
/// problem's rows and active [`boxes::Boxes`], so a faulty proposal can drop a base but never
/// produce an invalid cut.
pub trait BaseSource {
    /// Appends proposed [`BaseRecipe`]s for `purpose` into `out`, charging read work to `meter`.
    ///
    /// Defaults to [`ClassBases`], which selects bases purely from row classifications.
    fn bases(
        &self,
        purpose: BasePurpose,
        problem: &problem::MipProblem,
        slots: &slots::Slots,
        boxes: &boxes::Boxes,
        out: &mut Vec<BaseRecipe>,
        meter: &mut work::Meter,
    ) {
        ClassBases::new().bases(purpose, problem, slots, boxes, out, meter);
    }

    /// Declares whether this source reads from shared row classifications or performs its own scan.
    fn reading(&self) -> Reading {
        Reading::Classes
    }
}

/// Priority tier for `{0, 1/2}`-Chvátal-Gomory base admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ZeroHalfAdmission {
    /// Every column has finite non-steering lower and upper bounds.
    Bounded,
    /// At least one column has a free upper bound, with finite lower bounds on all columns.
    OneSidedInequality,
}

/// Default [`BaseSource`] selecting bases purely from row classifications and excess forms.
///
/// Reads precomputed classes and excess forms from [`slots::Slots`] when present, falling back to
/// classifying on demand and charging the read entries to the supplied [`work::Meter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassBases;

impl ClassBases {
    /// Creates a [`ClassBases`] source.
    pub fn new() -> ClassBases {
        ClassBases
    }

    fn proposes(purpose: BasePurpose, class: &class::Class, vub_flow: bool) -> bool {
        let shows = |wanted: class::Property| class.properties().has(wanted);
        if class.standing() != class::Standing::Candidate {
            return false;
        }

        match purpose {
            BasePurpose::Ceiling => {
                !shows(class::Property::Unbounded)
                    && (shows(class::Property::Knapsack)
                        || shows(class::Property::MixedBinary)
                        || (class.binaries() >= 2 && !shows(class::Property::UnitBinary)))
                    && !shows(class::Property::VariableBound)
            }
            BasePurpose::Aggregation => {
                (class.integers() > 0 || shows(class::Property::FlowLike) || vub_flow)
                    && !shows(class::Property::UnitBinary)
                    && !shows(class::Property::VariableBound)
            }
            BasePurpose::Flow => {
                vub_flow
                    && !shows(class::Property::UnitBinary)
                    && !shows(class::Property::VariableBound)
            }
            BasePurpose::ZeroHalf => {
                !shows(class::Property::Unbounded)
                    && class.integral()
                    && !shows(class::Property::VariableBound)
            }
            BasePurpose::ConflictRows => {
                !shows(class::Property::Unbounded) && class.binaries() >= 2
            }
            BasePurpose::VubOrder => false,
        }
    }

    pub(crate) fn zero_half_admission(
        problem: &problem::MipProblem,
        boxes: &boxes::Boxes,
        class: &class::Class,
    ) -> Option<ZeroHalfAdmission> {
        let shows = |wanted: class::Property| class.properties().has(wanted);
        if class.standing() != class::Standing::Candidate
            || !class.integral()
            || shows(class::Property::VariableBound)
        {
            return None;
        }
        if !shows(class::Property::Unbounded) {
            return Some(ZeroHalfAdmission::Bounded);
        }
        let row = problem.rows().get(class.row())?;
        let sides = boxes.problem_row_sides(class.row())?;
        let is_equality = matches!(
            sides,
            (column::Side::Finite(lo), column::Side::Finite(hi)) if lo == hi
        );
        if is_equality {
            let rhs = match sides {
                (_, column::Side::Finite(hi)) => hi,
                _ => return None,
            };
            if rhs.rem_euclid(2) == 0 {
                return None;
            }
        }
        let all_finite_lower = row.terms().iter().all(|(col, _)| {
            boxes.map().column(*col).is_some_and(|id| {
                !boxes.column_steering(id).lower
                    && matches!(boxes.column_sides(id), Some((column::Side::Finite(_), _)))
            })
        });
        all_finite_lower.then_some(ZeroHalfAdmission::OneSidedInequality)
    }

    // A unit binary packing (`Σ y ≤ 1`) or covering (`Σ y ≥ 1`) side, as written with either sign.
    fn packing(problem: &problem::MipProblem, boxes: &boxes::Boxes, class: &class::Class) -> bool {
        let (Some(row), Some(range)) = (
            problem.rows().get(class.row()),
            boxes.problem_row(class.row()),
        ) else {
            return false;
        };
        let bound = match class.side() {
            bound::Side::Upper => i128::from(range.upper()),
            bound::Side::Lower => i128::from(range.lower()),
        };

        class.properties().has(class::Property::UnitBinary)
            && (bound == 1 || bound == -1)
            && row
                .terms()
                .iter()
                .all(|(_, value)| i128::from(*value) == bound)
    }

    fn recipe(row: core_row::Id, side: bound::Side) -> BaseRecipe {
        match side {
            bound::Side::Upper => BaseRecipe::row(row, 1),
            bound::Side::Lower => BaseRecipe::row(row, -1),
        }
    }

    // Both sides of an equality often give a cut in the same round, and append order decides which
    // optimal vertex the next round separates at; aggregation takes lower first, others upper first.
    fn order(purpose: BasePurpose, side: bound::Side) -> u8 {
        match (purpose, side) {
            (BasePurpose::Aggregation, bound::Side::Lower) => 0,
            (BasePurpose::Aggregation, bound::Side::Upper) => 1,
            (
                BasePurpose::Ceiling
                | BasePurpose::Flow
                | BasePurpose::ZeroHalf
                | BasePurpose::ConflictRows
                | BasePurpose::VubOrder,
                side,
            ) => ClassBases::rank(side),
        }
    }

    fn rank(side: bound::Side) -> u8 {
        match side {
            bound::Side::Upper => 0,
            bound::Side::Lower => 1,
        }
    }
}

impl BaseSource for ClassBases {
    fn bases(
        &self,
        purpose: BasePurpose,
        problem: &problem::MipProblem,
        slots: &slots::Slots,
        boxes: &boxes::Boxes,
        out: &mut Vec<BaseRecipe>,
        meter: &mut work::Meter,
    ) {
        let classified;
        let classes = match slots.classes() {
            Some(classes) => classes,
            None => {
                classified = classifier::Classifier::new(problem, boxes, slots.vubs()).classes();
                meter.charge(
                    work::Units::new(0),
                    tally::Tally::separation(classified.read()),
                );
                &classified
            }
        };
        if purpose == BasePurpose::VubOrder {
            let mut narrow: Vec<BaseRecipe> = classes
                .bounds()
                .iter()
                .filter(|bound| bound.width() == variable_bound::Width::Narrow)
                .map(|bound| ClassBases::recipe(bound.row(), bound.side()))
                .collect();
            narrow.dedup();
            out.extend(narrow);
            return;
        }

        if purpose == BasePurpose::Flow
            && slots
                .vubs()
                .is_none_or(crate::lp::structure::vub::Vubs::is_empty)
        {
            return;
        }

        let equality = |row: core_row::Id| {
            problem
                .rows()
                .get(row)
                .is_some_and(|listed| matches!(listed.range(), row::Range::Equal(_)))
        };
        let forms: Vec<excess::Form> = match purpose {
            BasePurpose::Ceiling | BasePurpose::Aggregation => match slots.forms() {
                Some(forms) => forms.to_vec(),
                None => {
                    let (forms, read) = excess::Excess::new(problem, boxes).forms();
                    meter.charge(work::Units::new(0), tally::Tally::separation(read));
                    forms
                }
            },
            BasePurpose::Flow
            | BasePurpose::ZeroHalf
            | BasePurpose::ConflictRows
            | BasePurpose::VubOrder => Vec::new(),
        };
        // A side with an excess form is proposed as the form alone to avoid duplicate long bases.
        let formed: BTreeSet<(core_row::Id, u8)> = forms
            .iter()
            .map(|form| (form.row(), ClassBases::rank(form.side())))
            .collect();
        let vub_flow = |class: &class::Class| {
            let wants = match purpose {
                BasePurpose::Aggregation => class.integers() == 0,
                BasePurpose::Flow => true,
                BasePurpose::Ceiling
                | BasePurpose::ZeroHalf
                | BasePurpose::ConflictRows
                | BasePurpose::VubOrder => false,
            };
            wants
                && slots.vubs().is_some_and(|vubs| {
                    problem.rows().get(class.row()).is_some_and(|row| {
                        row.terms().iter().any(|(col, _)| {
                            boxes
                                .map()
                                .column(*col)
                                .is_some_and(|id| vubs.of(id).is_some())
                        })
                    })
                })
        };
        let continuous_chain = |class: &class::Class| {
            purpose == BasePurpose::Aggregation
                && class.standing() == class::Standing::Candidate
                && class.integers() == 0
                && !class.properties().has(class::Property::UnitBinary)
                && !class.properties().has(class::Property::VariableBound)
                && class.length() <= 48
        };
        let bare = classes
            .sides()
            .iter()
            .filter(|class| match purpose {
                BasePurpose::ZeroHalf => {
                    ClassBases::zero_half_admission(problem, boxes, class).is_some()
                }
                _ => {
                    ClassBases::proposes(purpose, class, vub_flow(class)) || continuous_chain(class)
                }
            })
            .filter(|class| match purpose {
                BasePurpose::Ceiling => !equality(class.row()),
                BasePurpose::ZeroHalf => {
                    (problem.rows().len() <= 8_000 && class.length() >= 3)
                        || equality(class.row())
                        || ClassBases::packing(problem, boxes, class)
                }
                BasePurpose::Aggregation
                | BasePurpose::Flow
                | BasePurpose::ConflictRows
                | BasePurpose::VubOrder => true,
            })
            .filter(|class| !formed.contains(&(class.row(), ClassBases::rank(class.side()))))
            .map(|class| {
                (
                    (class.row(), ClassBases::order(purpose, class.side()), 0_u8),
                    ClassBases::recipe(class.row(), class.side()),
                )
            });
        let mut proposed: Vec<((core_row::Id, u8, u8), BaseRecipe)> = bare
            .chain(forms.into_iter().map(|form| {
                (
                    (form.row(), ClassBases::rank(form.side()), 1_u8),
                    BaseRecipe::new(form.combination().to_vec(), Vec::new(), false),
                )
            }))
            .collect();
        proposed.sort_by_key(|(key, _)| *key);
        out.extend(proposed.into_iter().map(|(_, recipe)| recipe));
    }

    fn reading(&self) -> Reading {
        Reading::Classes
    }
}

/// Separation consumer for which a [`BaseSource`] proposes base inequalities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BasePurpose {
    /// Knapsack cover separator ceiling inequalities.
    Ceiling,
    /// Complemented mixed-integer rounding aggregation bases.
    Aggregation,
    /// Candidate single-node flow rows for lifted generalized flow cover separation.
    Flow,
    /// Candidate rows for `{0, 1/2}`-Chvátal-Gomory separation before slack filtering.
    ZeroHalf,
    /// Rows with binary columns inspected to construct the conflict graph.
    ConflictRows,
    /// Ordered two-column variable upper bound candidates (first match wins).
    VubOrder,
}

/// How a [`BaseSource`] obtains its structural inputs during root preparation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// Shares the cut layer's precomputed row classifications and excess forms via [`slots::Slots`].
    Classes,
    /// Scans the problem directly without precomputing shared classifications or excess forms.
    Own,
}

/// Exact integer recipe describing a base inequality from problem rows and bound substitutions.
///
/// Positive row multipliers weigh a row's upper side; negative multipliers weigh its lower side
/// rewritten as `≤`. Setting `negate` reverses the entire linear combination and is only accepted
/// when every combined row is fixed to an equality and `substitutions` is empty.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BaseRecipe {
    combination: Vec<(core_row::Id, i64)>,
    substitutions: Vec<Substitution>,
    negate: bool,
}

impl BaseRecipe {
    /// Constructs a recipe from row multipliers, bound substitutions, and an optional negation flag.
    pub fn new(
        combination: Vec<(core_row::Id, i64)>,
        substitutions: Vec<Substitution>,
        negate: bool,
    ) -> BaseRecipe {
        BaseRecipe {
            combination,
            substitutions,
            negate,
        }
    }

    /// Constructs a single-row recipe weighing one side of `row` by `multiplier`.
    pub fn row(row: core_row::Id, multiplier: i64) -> BaseRecipe {
        BaseRecipe::new(vec![(row, multiplier)], Vec::new(), false)
    }

    /// Returns the `(row, multiplier)` linear combination entries.
    pub fn combination(&self) -> &[(core_row::Id, i64)] {
        &self.combination
    }

    /// Returns the column bound substitutions added to the combination.
    pub fn substitutions(&self) -> &[Substitution] {
        &self.substitutions
    }

    /// Returns whether the combined equality is negated before rounding.
    pub fn negate(&self) -> bool {
        self.negate
    }
}

/// Column bound added to a [`BaseRecipe`] as a `≤` inequality scaled by `multiplier`.
///
/// Represents `multiplier · x ≤ multiplier · upper` for [`bound::Side::Upper`] and
/// `-multiplier · x ≤ -multiplier · lower` for [`bound::Side::Lower`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Substitution {
    column: column::Id,
    side: bound::Side,
    multiplier: i64,
}

impl Substitution {
    /// Creates a column-bound substitution for `column` on `side` scaled by `multiplier`.
    pub fn new(column: column::Id, side: bound::Side, multiplier: i64) -> Substitution {
        Substitution {
            column,
            side,
            multiplier,
        }
    }

    /// Returns the problem column whose bound is substituted.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Returns which side of the column's box is substituted.
    pub fn side(&self) -> bound::Side {
        self.side
    }

    /// Returns the positive integer scaling multiplier applied to the bound.
    pub fn multiplier(&self) -> i64 {
        self.multiplier
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::{bound, row as engine_row};

    use crate::cut::{base, fixture};
    use crate::lp::structure::class;
    use crate::model::{column, row};

    fn candidate(shown: &[class::Property], binaries: usize) -> class::Class {
        class::Class::new(
            row::Id::new(0),
            bound::Side::Upper,
            class::Standing::Candidate,
            class::Properties::of(shown.iter().copied()),
            2,
            binaries,
            binaries,
        )
    }

    // A knapsack side, one the gcd's rounding tightened among them, is a ceiling and aggregation base;
    // a unit binary side and a variable bound that is its own hull are neither, and a mixed binary
    // side the classifier did not find its own hull is both.
    #[test]
    fn a_side_is_a_ceiling_and_aggregation_base_unless_it_is_its_own_hull() {
        let purposes = [base::BasePurpose::Ceiling, base::BasePurpose::Aggregation];
        let proposed = |class: &class::Class| {
            purposes.map(|purpose| base::ClassBases::proposes(purpose, class, false))
        };

        assert_eq!(
            proposed(&candidate(
                &[class::Property::Binary, class::Property::Knapsack],
                2
            )),
            [true, true]
        );
        assert_eq!(
            proposed(&candidate(
                &[class::Property::Binary, class::Property::UnitBinary],
                2
            )),
            [false, false]
        );
        assert_eq!(
            proposed(&candidate(&[class::Property::MixedBinary], 1)),
            [true, true]
        );
        assert_eq!(
            proposed(&candidate(
                &[class::Property::MixedBinary, class::Property::VariableBound],
                1
            )),
            [false, false]
        );
        assert_eq!(
            proposed(&candidate(
                &[class::Property::MixedBinary, class::Property::Unbounded],
                1
            )),
            [false, true]
        );
        let continuous = class::Class::new(
            row::Id::new(1),
            bound::Side::Upper,
            class::Standing::Candidate,
            class::Properties::of([class::Property::Unbounded]),
            2,
            0,
            0,
        );
        assert!(!base::ClassBases::proposes(
            base::BasePurpose::Aggregation,
            &continuous,
            false
        ));
        assert!(base::ClassBases::proposes(
            base::BasePurpose::Aggregation,
            &continuous,
            true
        ));
        let flow = class::Class::new(
            row::Id::new(2),
            bound::Side::Upper,
            class::Standing::Candidate,
            class::Properties::of([class::Property::FlowLike, class::Property::Unbounded]),
            2,
            0,
            0,
        );
        assert!(base::ClassBases::proposes(
            base::BasePurpose::Aggregation,
            &flow,
            false
        ));
    }

    #[test]
    fn unit_binary_packing_and_covering_sides_accept_both_signs_without_overflow() {
        let cases = [
            (
                vec![1_i64, 1],
                engine_row::Range::AtMost(1),
                bound::Side::Upper,
                true,
            ),
            (
                vec![-1_i64, -1],
                engine_row::Range::AtLeast(-1),
                bound::Side::Lower,
                true,
            ),
            (
                vec![1_i64, 1],
                engine_row::Range::AtLeast(1),
                bound::Side::Lower,
                true,
            ),
            (
                vec![-1_i64, -1],
                engine_row::Range::AtMost(-1),
                bound::Side::Upper,
                true,
            ),
            (
                vec![-1_i64, -1],
                engine_row::Range::AtMost(1),
                bound::Side::Upper,
                false,
            ),
            (
                vec![1_i64, 1],
                engine_row::Range::AtMost(2),
                bound::Side::Upper,
                false,
            ),
            (
                vec![-1_i64, -1],
                engine_row::Range::AtLeast(i64::MIN),
                bound::Side::Lower,
                false,
            ),
        ];
        for (coeffs, range, side, expected) in cases {
            let mixed = fixture::Mixed::new(
                vec![(0, 1, column::Integrality::Integer); 2],
                vec![(coeffs, range)],
            );
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let class = class::Class::new(
                row::Id::new(0),
                side,
                class::Standing::Candidate,
                class::Properties::of([class::Property::Binary, class::Property::UnitBinary]),
                2,
                2,
                2,
            );
            assert_eq!(
                base::ClassBases::packing(&mixed.problem(), &boxes, &class),
                expected,
                "{range:?} {side:?}"
            );
        }
    }
}
