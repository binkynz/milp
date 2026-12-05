//! Numerically safe Gomory mixed-integer cuts from optimal simplex tableau rows.
//!
//! # References
//!
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

pub mod settings {
    //! Thresholds, room gating, progress checks, scoping, and commit verification for Gomory cuts.
    //!
    //! # References
    //!
    //! - Gérard Cornuéjols, François Margot, Giacomo Nannicini (2013). On the safety of Gomory cut generators. Mathematical Programming Computation 5(4):345-395.
    //! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_simplex::bound;

    use crate::control::work;
    use crate::cut::gomory;
    use crate::lp::objective;
    use crate::model::ratio;

    /// Numerical steering thresholds, gating, progress checks, and scoping for Gomory tableau passes.
    ///
    /// Enablement itself lives in [`crate::cut::families::Families`]. None of these fields compromise cut
    /// validity: every derived cut is rebuilt exactly from problem rows and active column boxes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Settings {
        /// Minimum distance from integrality required for a candidate's basic LP value.
        pub away: ratio::Ratio,
        /// Minimum fractional remainder distance required for a complemented right-hand side.
        pub away_rhs: ratio::Ratio,
        /// Maximum number of top-scored basic candidates attempted per tableau pass.
        pub candidates: Count,
        /// Minimum scaled row-multiplier share retained relative to the largest entry.
        pub min_weight: ratio::Ratio,
        /// Maximum ratio permitted between largest and smallest retained scaled multipliers.
        pub weight_range: Factor,
        /// Target bit width used when rounding basis-inverse multipliers to integers.
        pub multiplier_bits: Bits,
        /// Bit-width safety margin reserved below the engine coefficient limit when scaling.
        pub fit_margin: Bits,
        /// Maximum bound magnitude exponent (`2^bound_limit`) permitted when complementing variables.
        pub bound_limit: Bits,
        /// Maximum dynamism (`max |a_j| / min |a_j|`) permitted on a derived cut.
        pub max_range: Factor,
        /// Base maximum nonzero support permitted on a derived cut (plus 10% of columns).
        pub max_support: Count,
        /// Minimum Euclidean efficacy required to keep a derived Gomory cut.
        pub min_efficacy: ratio::Ratio,
        /// How Gomory cuts share or reserve per-round selection capacity.
        pub limit: Limit,
        /// Whether Gomory cuts must prove bound progress on a trial copy before entering the LP.
        pub progress: Progress,
        /// Which root round is allowed to run the Gomory tableau pass.
        pub room: Room,
        /// Whether an isolated Gomory pass sets its work aside from scheduling or charges it directly.
        pub aside: Aside,
        /// Which boxes a root Gomory pass measures variable bounds from.
        pub scope: Scope,
        /// Whether a round replays each Gomory cut from its trace before recording it in the pool.
        pub commit: Commit,
        /// Maximum Gomory passes permitted in one root loop when consecutive passes prove bound progress.
        pub max_passes: Count,
    }

    impl Default for Settings {
        fn default() -> Settings {
            let ratio = |numerator, denominator| {
                ratio::Ratio::new(numerator, denominator).unwrap_or(ratio::Ratio::ZERO)
            };

            Settings {
                away: ratio(1, 100),
                away_rhs: ratio(1, 100),
                candidates: Count::new(100),
                min_weight: ratio(1, 10_000),
                weight_range: Factor::new(10_000),
                multiplier_bits: Bits::new(20),
                fit_margin: Bits::new(2),
                bound_limit: Bits::new(30),
                max_range: Factor::new(1_000_000),
                max_support: Count::new(1_000),
                min_efficacy: ratio(1, 1_000_000),
                limit: Limit::Shared,
                progress: Progress::Off,
                room: Room::Always,
                aside: Aside::Apart,
                scope: Scope::Level,
                commit: Commit::Trusted,
                max_passes: Count::new(1),
            }
        }
    }

    /// Work-accounting mode when Gomory stands apart from standard cut families.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Aside {
        /// Exclude isolated Gomory tableau and trial-check work from slice scheduling settlement.
        #[default]
        Apart,
        /// Charge isolated Gomory work directly to the active slice and level budget.
        Charged,
    }

    impl Aside {
        /// Returns whether work is set aside given whether the family stands `apart`.
        pub fn sets_aside(self, apart: bool) -> bool {
            apart && self == Aside::Apart
        }
    }

    /// Bit count specifying multiplier precision, fit margin, or a power-of-two magnitude cap.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Bits(u32);

    impl Bits {
        /// Creates a bit-width value.
        pub const fn new(value: u32) -> Bits {
            Bits(value)
        }

        /// Returns the underlying bit count.
        pub fn get(self) -> u32 {
            self.0
        }

        /// Computes `2^bits`, saturating at `2^126` to stay within signed `i128`.
        pub fn power(self) -> i128 {
            1_i128 << self.0.min(126)
        }
    }

    /// Verification policy applied to Gomory cuts before committing them to the cut pool.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Commit {
        /// Accept cuts directly from the exact derivation pass.
        #[default]
        Trusted,
        /// Independently replay each Gomory cut from its [`super::trace::MirTrace`] and drop mismatches.
        Replayed,
    }

    /// Bounded count used for candidate caps, support limits, and probing budgets.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Count(u32);

    impl Count {
        /// Creates a count value.
        pub const fn new(value: u32) -> Count {
            Count(value)
        }

        /// Returns the underlying `u32` count.
        pub fn get(self) -> u32 {
            self.0
        }
    }

    /// Positive integer ratio cap between largest and smallest magnitudes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Factor(u64);

    impl Factor {
        /// Creates a magnitude factor.
        pub const fn new(value: u64) -> Factor {
            Factor(value)
        }

        /// Returns the underlying `u64` factor.
        pub fn get(self) -> u64 {
            self.0
        }

        /// Returns a floating-point approximation for steering comparisons.
        pub fn approximate(self) -> f64 {
            self.0 as f64
        }
    }

    /// Per-round selection cap policy for Gomory cuts relative to standard cut families.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Limit {
        /// Compete inside the single round limit alongside standard families.
        Shared,
        /// Select standard cuts first, then select Gomory cuts under this share of the round limit.
        Own(ratio::Ratio),
    }

    impl Limit {
        /// Returns whether Gomory stands apart from standard families under `progress`.
        pub fn apart(self, progress: Progress) -> bool {
            self != Limit::Shared || progress != Progress::Off
        }

        /// Computes Gomory's separate cut count cap beside a `shared` round limit under `progress`.
        ///
        /// Returns `None` when Gomory does not stand apart.
        pub fn own(self, shared: usize, progress: Progress) -> Option<usize> {
            match self {
                Limit::Shared => self.apart(progress).then_some(shared),
                Limit::Own(share) => {
                    let scaled = u64::try_from(shared)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(u64::from(share.numerator()))
                        / u64::from(share.denominator().get());
                    Some(usize::try_from(scaled).unwrap_or(usize::MAX))
                }
            }
        }
    }

    /// Trial-copy progress check gating whether Gomory cuts enter the node LP.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Progress {
        /// Append selected Gomory cuts directly without a trial check.
        Off,
        /// Solve selected Gomory cuts on a trial LP copy and keep them only if the proven grid bound rises.
        Grid,
    }

    impl Progress {
        /// Evaluates whether `after` improves on `before` under `objective` to keep or reject a pass.
        pub fn judge(
            self,
            objective: &objective::Objective,
            before: &bound::Safe,
            after: &bound::Safe,
        ) -> gomory::Verdict {
            let kept = match self {
                Progress::Off => true,
                Progress::Grid => match (objective.bound(before), objective.bound(after)) {
                    (Some(before), Some(after)) => after > before,
                    (None, Some(_)) => true,
                    (_, None) => false,
                },
            };

            match kept {
                true => gomory::Verdict::Kept,
                false => gomory::Verdict::Rejected,
            }
        }
    }

    /// Deterministic work gate deciding which root round may run a Gomory tableau pass.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Room {
        /// Run in the first root round.
        #[default]
        Always,
        /// Run in the first round starting after at least this many work grains have been spent.
        After(Count),
        /// Run once on its own when the standard cutting-plane loop would otherwise terminate.
        Stall,
        /// Run once this share of cumulative root work covers the estimated pass cost.
        Share(ratio::Ratio),
    }

    impl Room {
        pub(crate) fn opens(
            self,
            (rooted, spent): (work::Units, work::Units),
            grain: work::Units,
            estimate: work::Units,
        ) -> bool {
            match self {
                Room::Always => true,
                Room::After(grains) => {
                    spent.get() >= grain.get().saturating_mul(u64::from(grains.get()))
                }
                Room::Stall => false,
                Room::Share(_) => self
                    .allowance((rooted, spent))
                    .is_some_and(|allowance| allowance >= estimate),
            }
        }

        pub(crate) fn allowance(
            self,
            (rooted, spent): (work::Units, work::Units),
        ) -> Option<work::Units> {
            match self {
                Room::Share(share) => Some(rooted.add(spent).portion(
                    u64::from(share.numerator()),
                    u64::from(share.denominator().get()),
                )),
                Room::Always | Room::After(_) | Room::Stall => None,
            }
        }
    }

    /// Box validity scope read by a root-level Gomory tableau pass.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub enum Scope {
        /// Read the level-entry boxes so cuts remain valid across later levels.
        #[default]
        Level,
        /// Read engine boxes including incumbent-cutoff fixings so cuts apply to the current level only.
        Cutoff,
    }
}
pub mod trace {
    //! Replayable derivation traces for Gomory mixed-integer cuts and certificate split stating.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use std::collections::BTreeMap;

    use milp_simplex::{bound, row};

    use crate::certificate;
    use crate::certificate::derivation;
    use crate::cut;
    use crate::cut::exact;
    use crate::cut::gomory::{self, base};
    use crate::cut::mir::{self, gmi};
    use crate::lp::row as lp_row;
    use crate::lp::{domain, formulation};
    use crate::model::column;
    use crate::space::validity;

    /// Complete exact derivation trace of a Gomory tableau cut.
    ///
    /// Records every row multiplier, activity box and validity source, integer activity GCD,
    /// variable bound complement, candidate divisor, scaling multiple, and right-hand side rounding
    /// mode so the cut can be replayed independently and stated as a split disjunction.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct MirTrace {
        rows: Vec<(row::Id, i64)>,
        records: Vec<(row::Id, cut::RowRef)>,
        boxes: Vec<(row::Id, domain::Interval, Source)>,
        integral: Vec<(row::Id, i64)>,
        complement: Vec<(gomory::Var, mir::Shift)>,
        candidate: gomory::Var,
        divisor: i128,
        k: i64,
        right: Right,
        relaxed: Option<exact::RelaxedTrace>,
    }

    impl MirTrace {
        /// Iterates over the node LP row identifiers combined in this trace, in canonical order.
        #[cfg(feature = "testing")]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn rows(&self) -> impl Iterator<Item = row::Id> + '_ {
            self.rows.iter().map(|(id, _)| *id)
        }

        /// Computes the joined [`validity::Validity`] across every box read by this trace.
        ///
        /// Returns `None` if the trace read no boxes or if two boxes belong to incompatible levels.
        pub fn validity(&self) -> Option<validity::Validity> {
            let mut sources = self.boxes.iter().map(|(_, _, source)| source.validity());
            validity::Validity::joined(sources.next()?, sources)
        }

        /// Returns whether the derived cut's right-hand side was GCD-rounded or kept exact.
        #[cfg(feature = "testing")]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn right(&self) -> Right {
            self.right
        }

        pub(crate) fn new(inputs: TraceInputs, rounding: TraceRounding) -> MirTrace {
            MirTrace {
                rows: inputs.rows,
                records: inputs.records,
                boxes: inputs.boxes,
                integral: inputs.integral,
                complement: inputs.complement,
                candidate: rounding.candidate,
                divisor: rounding.divisor,
                k: rounding.k,
                right: rounding.right,
                relaxed: rounding.relaxed,
            }
        }

        pub(crate) fn multipliers(&self) -> &[(row::Id, i64)] {
            &self.rows
        }

        pub(crate) fn record_for(&self, id: row::Id) -> Option<cut::RowRef> {
            let pos = self
                .records
                .binary_search_by_key(&id, |(listed, _)| *listed)
                .ok()?;
            self.records.get(pos).map(|(_, record)| *record)
        }

        pub(crate) fn boxes(&self) -> &[(row::Id, domain::Interval, Source)] {
            &self.boxes
        }

        pub(crate) fn integral(&self) -> &[(row::Id, i64)] {
            &self.integral
        }

        pub(crate) fn complement(&self) -> &[(gomory::Var, mir::Shift)] {
            &self.complement
        }

        pub(crate) fn candidate(&self) -> gomory::Var {
            self.candidate
        }

        pub(crate) fn divisor(&self) -> i128 {
            self.divisor
        }

        pub(crate) fn k(&self) -> i64 {
            self.k
        }

        pub(crate) fn relaxed(&self) -> Option<&exact::RelaxedTrace> {
            self.relaxed.as_ref()
        }

        // Translates this trace into a certificate split disjunction over problem columns and rows.
        pub(crate) fn stated(
            &self,
            formulation: &formulation::Formulation,
        ) -> Option<derivation::Split> {
            let map = formulation.map();
            let rows = gomory::RowMap::from_rows(formulation.rows());
            let ranges: BTreeMap<row::Id, domain::Interval> = self
                .boxes
                .iter()
                .map(|(id, range, _)| (*id, *range))
                .collect();
            let base =
                base::ActivityBase::ranged(&self.rows, &rows, |id| ranges.get(&id).copied(), map)
                    .ok()?;
            let complements: BTreeMap<gomory::Var, mir::Shift> =
                self.complement.iter().copied().collect();
            let gmi = gmi::Gmi::new(&base, &complements, self.candidate, map).ok()?;
            if gmi.divisor() != self.divisor || self.divisor <= 0 {
                return None;
            }
            let k = i128::from(self.k);
            let (measured, _, row) = gmi.round(&base, k).ok()?;
            let measured: BTreeMap<gomory::Var, i128> = measured.into_iter().collect();
            let divisor = self.divisor;
            let upper = gmi.upper().checked_mul(k)?;
            let remainder = upper.rem_euclid(divisor);
            let quotient = upper.div_euclid(divisor);
            let keep = divisor.checked_sub(remainder)?;

            let mut disjunction: BTreeMap<column::Id, i128> = BTreeMap::new();
            let mut beta = quotient;
            let (mut first, mut second) = (
                vec![(derivation::Premised::Assumed, keep)],
                vec![(derivation::Premised::Assumed, remainder)],
            );
            let add_arm_weight = |list: &mut Vec<(derivation::Premised, i128)>,
                                  premise: derivation::Premised,
                                  weight: i128|
             -> Option<()> {
                if let Some((_, existing)) = list.iter_mut().find(|(p, _)| *p == premise) {
                    *existing = existing.checked_add(weight)?;
                } else {
                    list.push((premise, weight));
                }
                Some(())
            };
            for (var, value, shift, integrality) in gmi.terms() {
                let c = value.checked_mul(k)?;
                let pi = match integrality {
                    column::Integrality::Integer => c
                        .div_euclid(divisor)
                        .checked_add(i128::from(c.rem_euclid(divisor) > remainder))?,
                    column::Integrality::Continuous => 0,
                };
                let alpha = measured.get(var).copied().unwrap_or(0);
                let (sign, bound, side) = match shift {
                    mir::Shift::Lower(bound) => (1_i128, *bound, bound::Side::Lower),
                    mir::Shift::Upper(bound) => (-1_i128, *bound, bound::Side::Upper),
                };
                let (premise, expanded) = match var {
                    gomory::Var::Column(id) => (
                        derivation::Premised::Column {
                            column: id.problem(),
                            side,
                            value: bound,
                        },
                        vec![(id.problem(), 1_i128)],
                    ),
                    gomory::Var::Activity(id) => {
                        let named = match rows.get(id)?.origin() {
                            lp_row::Origin::Problem(problem) => {
                                certificate::Named::Problem(problem)
                            }
                            lp_row::Origin::Cut => {
                                if side != bound::Side::Upper {
                                    return None;
                                }
                                certificate::Named::Record(self.record_for(*id)?)
                            }
                        };
                        let activity = base.activity(*id)?;
                        let gcd = activity.divisor();
                        let terms = activity
                            .terms()
                            .iter()
                            .map(|(column, coefficient)| {
                                (coefficient.checked_rem(gcd)? == 0)
                                    .then(|| (column.problem(), i128::from(coefficient / gcd)))
                            })
                            .collect::<Option<Vec<_>>>()?;
                        (
                            derivation::Premised::Row {
                                row: named,
                                side,
                                divisor: gcd,
                                value: bound,
                            },
                            terms,
                        )
                    }
                };
                let signed = pi.checked_mul(sign)?;
                if signed != 0 {
                    for (column, coefficient) in &expanded {
                        let entry = disjunction.entry(*column).or_insert(0);
                        *entry = entry.checked_add(signed.checked_mul(*coefficient)?)?;
                    }
                    beta = beta.checked_add(signed.checked_mul(i128::from(bound))?)?;
                }
                let under = keep.checked_mul(pi)?.checked_sub(alpha)?;
                let over = c
                    .checked_sub(remainder.checked_mul(pi)?)?
                    .checked_sub(alpha)?;
                if under < 0 || over < 0 {
                    return None;
                }
                if under > 0 {
                    add_arm_weight(&mut first, premise, under)?;
                }
                if over > 0 {
                    add_arm_weight(&mut second, premise, over)?;
                }
            }

            let implied = match &self.relaxed {
                None => derivation::Halfspace::new(
                    row.terms()
                        .map(|(id, value)| (id.problem(), value))
                        .collect(),
                    row.upper(),
                ),
                Some(relaxed) => {
                    let d = relaxed.divisor();
                    if d <= 1 {
                        return None;
                    }
                    let mut final_terms = Vec::new();
                    let mut final_upper = row.upper();
                    for (col, coeff) in row.terms() {
                        let q_lo = coeff.div_euclid(d);
                        let r_lo = coeff.checked_sub(q_lo.checked_mul(d)?)?;
                        if r_lo == 0 {
                            if q_lo != 0 {
                                final_terms.push((col.problem(), coeff));
                            }
                            continue;
                        }
                        let pos = relaxed
                            .bounds()
                            .binary_search_by_key(&col, |(id, ..)| *id)
                            .ok()?;
                        let &(_, side, bound_val) = relaxed.bounds().get(pos)?;
                        let (q, r, weight) = match side {
                            bound::Side::Lower => (q_lo, r_lo, r_lo),
                            bound::Side::Upper => {
                                let r = r_lo.checked_sub(d)?;
                                (q_lo.checked_add(1)?, r, r.checked_neg()?)
                            }
                        };
                        if weight <= 0 {
                            return None;
                        }
                        let premise = derivation::Premised::Column {
                            column: col.problem(),
                            side,
                            value: bound_val,
                        };
                        add_arm_weight(&mut first, premise, weight)?;
                        add_arm_weight(&mut second, premise, weight)?;
                        final_upper =
                            final_upper.checked_sub(r.checked_mul(i128::from(bound_val))?)?;
                        if q != 0 {
                            final_terms.push((col.problem(), d.checked_mul(q)?));
                        }
                    }
                    if final_terms.is_empty() {
                        return None;
                    }
                    derivation::Halfspace::new(final_terms, final_upper)
                }
            };

            Some(derivation::Split::new(
                derivation::Halfspace::new(
                    disjunction
                        .into_iter()
                        .filter(|(_, value)| *value != 0)
                        .collect(),
                    beta,
                ),
                [
                    derivation::Arm::new(1, first),
                    derivation::Arm::new(1, second),
                ],
                implied,
            ))
        }
    }

    /// Whether the cut's right-hand side was rounded down by the coefficient GCD or kept exact.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Right {
        /// All cut columns are integer and the right-hand side was divided with floor rounding.
        Rounded,
        /// At least one column is continuous or the division was exact without rounding.
        Kept,
    }

    /// Origin of an activity box recorded inside a [`MirTrace`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Source {
        /// Read from active boxes carrying the given [`validity::Validity`].
        Boxes(validity::Validity),
    }

    impl Source {
        /// Returns the validity associated with this box source.
        pub fn validity(self) -> validity::Validity {
            match self {
                Source::Boxes(validity) => validity,
            }
        }
    }

    pub(crate) struct TraceInputs {
        pub(crate) rows: Vec<(row::Id, i64)>,
        pub(crate) records: Vec<(row::Id, cut::RowRef)>,
        pub(crate) boxes: Vec<(row::Id, domain::Interval, Source)>,
        pub(crate) integral: Vec<(row::Id, i64)>,
        pub(crate) complement: Vec<(gomory::Var, mir::Shift)>,
    }

    pub(crate) struct TraceRounding {
        pub(crate) candidate: gomory::Var,
        pub(crate) divisor: i128,
        pub(crate) k: i64,
        pub(crate) right: Right,
        pub(crate) relaxed: Option<exact::RelaxedTrace>,
    }
}

pub(crate) mod attempt {
    //! Safety filters for Gomory cuts.
    //!
    //! # References
    //!
    //! - Gérard Cornuéjols, François Margot, Giacomo Nannicini (2013). On the safety of Gomory cut generators. Mathematical Programming Computation 5(4):345-395.

    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::cut;
    use crate::cut::gomory::{self, base, multipliers, pass, settings, trace};
    use crate::cut::mir::{self, gmi};
    use crate::cut::{exact, pool};
    use crate::lp::{boxes, map, vertex};
    use crate::model::column;

    pub(crate) struct Prepared {
        pub(crate) multipliers: multipliers::Multipliers,
        pub(crate) base: base::ActivityBase,
        pub(crate) complements: BTreeMap<gomory::Var, mir::Shift>,
        pub(crate) gmi: gmi::Gmi,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Attempt<'a> {
        rows: &'a gomory::RowMap<'a>,
        boxes: &'a boxes::Boxes,
        map: &'a map::Map,
        point: &'a vertex::Vertex,
        reading: &'a pass::Reading,
        settings: &'a settings::Settings,
    }

    impl<'a> Attempt<'a> {
        pub(crate) fn new(
            rows: &'a gomory::RowMap<'a>,
            boxes: &'a boxes::Boxes,
            map: &'a map::Map,
            point: &'a vertex::Vertex,
            reading: &'a pass::Reading,
            settings: &'a settings::Settings,
        ) -> Attempt<'a> {
            Attempt {
                rows,
                boxes,
                map,
                point,
                reading,
                settings,
            }
        }

        #[cfg(test)]
        pub(crate) fn map(&self) -> &'a map::Map {
            self.map
        }

        #[cfg(test)]
        pub(crate) fn inputs(&self) -> (&'a gomory::RowMap<'a>, &'a boxes::Boxes) {
            (self.rows, self.boxes)
        }

        pub(crate) fn derive(
            &self,
            candidate: &multipliers::Candidate,
            inverse: Option<&[(row::Id, f64)]>,
        ) -> (Result<cut::Cut, gomory::Skip>, gomory::Zeroed, u64) {
            match self.prepare(candidate, inverse) {
                Ok(prepared) => (
                    self.round(candidate, &prepared),
                    prepared.multipliers.zeroed(),
                    prepared.base.read(),
                ),
                Err((skip, zeroed, read)) => (Err(skip), zeroed, read),
            }
        }

        pub(crate) fn prepare(
            &self,
            candidate: &multipliers::Candidate,
            inverse: Option<&[(row::Id, f64)]>,
        ) -> Result<Prepared, (gomory::Skip, gomory::Zeroed, u64)> {
            let inverse = inverse.ok_or((gomory::Skip::Unread, gomory::Zeroed::default(), 0))?;
            let multipliers = multipliers::Multipliers::new(
                inverse,
                candidate.own(),
                self.rows,
                self.reading.basic(),
                self.boxes,
                self.settings,
            )
            .map_err(|skip| (skip, gomory::Zeroed::default(), 0))?;
            let zeroed = multipliers.zeroed();
            let base =
                base::ActivityBase::new(multipliers.multipliers(), self.rows, self.boxes, self.map)
                    .map_err(|skip| (skip, zeroed, 0))?;
            let read = base.read();
            let measure = base::Measure::new(
                self.boxes,
                self.rows,
                self.reading.sittings(),
                self.point,
                self.settings.bound_limit.power(),
            );
            let complements = measure
                .complements(&base)
                .map_err(|skip| (skip, zeroed, read))?;
            let gmi = gmi::Gmi::new(&base, &complements, candidate.var(), self.map)
                .map_err(|skip| (skip, zeroed, read))?;

            Ok(Prepared {
                multipliers,
                base,
                complements,
                gmi,
            })
        }

        #[cfg(test)]
        pub(crate) fn trace(
            &self,
            candidate: &multipliers::Candidate,
            multipliers: &multipliers::Multipliers,
            base: &base::ActivityBase,
            complements: &BTreeMap<gomory::Var, mir::Shift>,
            divisor: i128,
            row: &exact::Derivation,
        ) -> trace::MirTrace {
            self.trace_with(
                candidate,
                (multipliers, base, complements),
                (divisor, 1),
                row,
                None,
            )
        }

        fn trace_with(
            &self,
            candidate: &multipliers::Candidate,
            (multipliers, base, complements): (
                &multipliers::Multipliers,
                &base::ActivityBase,
                &BTreeMap<gomory::Var, mir::Shift>,
            ),
            (divisor, k): (i128, i64),
            row: &exact::Derivation,
            relaxed: Option<exact::RelaxedTrace>,
        ) -> trace::MirTrace {
            let integral = base
                .activities()
                .filter(|(_, activity)| activity.integrality() == column::Integrality::Integer)
                .map(|(id, activity)| (id, activity.divisor()))
                .collect();
            let rounded = row
                .terms()
                .all(|(id, _)| self.map.integrality(id) == Some(column::Integrality::Integer));
            let mut records: Vec<(row::Id, cut::RowRef)> = multipliers
                .multipliers()
                .iter()
                .filter_map(|(id, _)| Some((*id, self.rows.record_of(id)?)))
                .collect();
            records.sort_by_key(|(id, _)| *id);

            trace::MirTrace::new(
                trace::TraceInputs {
                    rows: multipliers.multipliers().to_vec(),
                    records,
                    boxes: base
                        .activities()
                        .map(|(id, activity)| {
                            (
                                id,
                                activity.range(),
                                trace::Source::Boxes(self.boxes.validity()),
                            )
                        })
                        .collect(),
                    integral,
                    complement: complements
                        .iter()
                        .map(|(var, shift)| (*var, *shift))
                        .collect(),
                },
                trace::TraceRounding {
                    candidate: candidate.var(),
                    divisor,
                    k,
                    right: match rounded {
                        true => trace::Right::Rounded,
                        false => trace::Right::Kept,
                    },
                    relaxed,
                },
            )
        }

        fn round(
            &self,
            candidate: &multipliers::Candidate,
            prepared: &Prepared,
        ) -> Result<cut::Cut, gomory::Skip> {
            let away = self.settings.away_rhs.approximate();
            let mut best: Option<(
                i64,
                Vec<(gomory::Var, i128)>,
                i128,
                exact::Derivation,
                cut::Cut,
                Option<exact::RelaxedTrace>,
                f64,
            )> = None;
            let last_skip = self.try_multipliers(
                &prepared.base,
                &prepared.gmi,
                &[1_i64, 2, 3],
                away,
                &mut best,
            );

            let Some((k, measured, right, row, cut, relaxed, _)) = best else {
                return Err(last_skip.unwrap_or(gomory::Skip::Window));
            };
            let trace = self.trace_with(
                candidate,
                (&prepared.multipliers, &prepared.base, &prepared.complements),
                (prepared.gmi.divisor(), k),
                &row,
                relaxed,
            );
            #[cfg(any(test, feature = "testing"))]
            self.check(&trace, (&measured, right, &row, &cut));
            #[cfg(not(any(test, feature = "testing")))]
            let _ = (measured, right);
            Ok(cut.proven(pool::Proof::Mir(std::sync::Arc::new(trace))))
        }

        fn try_multipliers(
            &self,
            base: &base::ActivityBase,
            gmi: &gmi::Gmi,
            multipliers: &[i64],
            away: f64,
            best: &mut Option<(
                i64,
                Vec<(gomory::Var, i128)>,
                i128,
                exact::Derivation,
                cut::Cut,
                Option<exact::RelaxedTrace>,
                f64,
            )>,
        ) -> Option<gomory::Skip> {
            let mut last_skip: Option<gomory::Skip> = None;
            for &k in multipliers {
                let k_wide = i128::from(k);
                let Some(fraction) = gmi.fraction(k_wide) else {
                    last_skip = Some(gomory::Skip::OverflowRound);
                    continue;
                };
                if !(fraction >= away && fraction <= 1.0 - away) {
                    last_skip.get_or_insert(gomory::Skip::Window);
                    continue;
                }
                let (measured, right, row) = match gmi.round(base, k_wide) {
                    Ok(res) => res,
                    Err(skip) => {
                        last_skip = Some(skip);
                        continue;
                    }
                };
                let (cut, relaxed) = match row
                    .cut(cut::Family::Gomory, self.map, self.boxes)
                    .filter(|cut| gomory::Fit::new(self.boxes).admits(cut))
                {
                    Some(cut) => (cut, None),
                    None => match row
                        .relaxed_cut_traced(
                            cut::Family::Gomory,
                            self.map,
                            self.boxes,
                            self.point,
                            1_i128 << 24,
                        )
                        .filter(|(cut, _)| gomory::Fit::new(self.boxes).admits(cut))
                    {
                        Some((cut, trace)) => (cut, Some(trace)),
                        None => {
                            last_skip = Some(gomory::Skip::OverflowFit);
                            continue;
                        }
                    },
                };
                if let Err(skip) = self.filter(&cut) {
                    last_skip = Some(skip);
                    continue;
                }
                let efficacy = cut.efficacy(self.point);
                let replace = match best.as_ref() {
                    None => true,
                    Some((_, _, _, _, _, _, prev_eff)) => {
                        efficacy.total_cmp(prev_eff) == std::cmp::Ordering::Greater
                    }
                };
                if replace {
                    *best = Some((k, measured, right, row, cut, relaxed, efficacy));
                    break;
                }
            }
            last_skip
        }

        fn filter(&self, cut: &cut::Cut) -> Result<(), gomory::Skip> {
            let magnitudes = cut.terms().iter().map(|(_, value)| value.unsigned_abs());
            let (smallest, largest) = magnitudes.fold((u64::MAX, 0), |(small, large), value| {
                (small.min(value), large.max(value))
            });
            if largest as f64 > self.settings.max_range.approximate() * smallest as f64 {
                return Err(gomory::Skip::Range);
            }
            let support = u64::from(self.settings.max_support.get())
                .saturating_add(self.map.count() as u64 / 10);
            if cut.terms().len() as u64 > support {
                return Err(gomory::Skip::Support);
            }
            let efficacy = cut.efficacy(self.point);
            if efficacy.is_nan() || efficacy < self.settings.min_efficacy.approximate() {
                return Err(gomory::Skip::Efficacy);
            }

            Ok(())
        }

        #[cfg(any(test, feature = "testing"))]
        fn check(
            &self,
            trace: &trace::MirTrace,
            (measured, right, row, cut): (
                &[(gomory::Var, i128)],
                i128,
                &exact::Derivation,
                &cut::Cut,
            ),
        ) {
            use crate::cut::gomory::replay;

            let replay = replay::Replay::new(self.rows, self.boxes, self.map);
            assert!(
                replay.admitted(trace),
                "a tableau cut reads only the node LP's rows and the level's boxes: {trace:?}"
            );
            assert_eq!(
                replay.cut(trace),
                Some(replay::ReplayedCut {
                    measured: measured.to_vec(),
                    right,
                    row: row.clone(),
                    cut: Some(cut.clone()),
                }),
                "a tableau cut replays from its trace"
            );
            assert!(
                replay::Certificate::new(self.rows, self.boxes, self.map)
                    .holds(trace, measured, right, row),
                "a tableau cut follows from both sides of its split: {trace:?}"
            );
            assert_eq!(
                trace.validity(),
                Some(self.boxes.validity()),
                "a tableau cut holds where the level's boxes do"
            );
            #[cfg(feature = "testing")]
            crate::cut::record::Record::traced(cut, trace);
        }
    }
}
pub(crate) mod base {
    //! Exact tableau-row base, integer slack variables, and bound choice in Gomory derivations.
    //!
    //! # References
    //!
    //! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
    //! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

    use std::collections::BTreeMap;

    use milp_simplex::{column as engine_column, row};

    use crate::cut::gomory::{self, pass};
    use crate::cut::mir;
    use crate::lp::row as lp_row;
    use crate::lp::{boxes, column, domain, map, vertex};
    use crate::model::column as core_column;

    // A tableau row rebuilt exactly from integer multipliers: Σ_r λ_r·(a_r·x − s_r) = 0, each row's
    // activity s_r a variable of its own (s_r/g_r for a row of integer columns).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct ActivityBase {
        terms: BTreeMap<gomory::Var, i128>,
        activities: BTreeMap<row::Id, Activity>,
    }

    impl ActivityBase {
        pub(crate) fn new(
            multipliers: &[(row::Id, i64)],
            rows: &gomory::RowMap<'_>,
            boxes: &boxes::Boxes,
            map: &map::Map,
        ) -> Result<ActivityBase, gomory::Skip> {
            ActivityBase::ranged(multipliers, rows, |id| boxes.row(id), map)
        }

        pub(crate) fn ranged(
            multipliers: &[(row::Id, i64)],
            rows: &gomory::RowMap<'_>,
            range: impl Fn(row::Id) -> Option<domain::Interval>,
            map: &map::Map,
        ) -> Result<ActivityBase, gomory::Skip> {
            let overflow = || gomory::Skip::OverflowBase;
            let mut terms: BTreeMap<gomory::Var, i128> = BTreeMap::new();
            let mut activities = BTreeMap::new();

            for (id, multiplier) in multipliers {
                let row = rows.get(id).ok_or_else(overflow)?;
                let range = range(*id).ok_or_else(overflow)?;
                let activity = Activity::new(row.terms(), range, map)?;
                let multiplier = i128::from(*multiplier);
                for (column, value) in row.terms() {
                    let entry = terms.entry(gomory::Var::Column(*column)).or_insert(0);
                    *entry = multiplier
                        .checked_mul(i128::from(*value))
                        .and_then(|product| entry.checked_add(product))
                        .ok_or_else(overflow)?;
                }
                let entry = terms.entry(gomory::Var::Activity(*id)).or_insert(0);
                *entry = multiplier
                    .checked_mul(i128::from(activity.divisor()))
                    .and_then(|product| entry.checked_sub(product))
                    .ok_or_else(overflow)?;
                activities.insert(*id, activity);
            }

            Ok(ActivityBase {
                terms: terms.into_iter().filter(|(_, value)| *value != 0).collect(),
                activities,
            })
        }

        pub(crate) fn terms(&self) -> impl Iterator<Item = (gomory::Var, i128)> + '_ {
            self.terms.iter().map(|(var, value)| (*var, *value))
        }

        pub(crate) fn activity(&self, row: row::Id) -> Option<&Activity> {
            self.activities.get(&row)
        }

        pub(crate) fn activities(&self) -> impl Iterator<Item = (row::Id, &Activity)> + '_ {
            self.activities.iter().map(|(id, activity)| (*id, activity))
        }

        pub(crate) fn integrality(
            &self,
            var: gomory::Var,
            map: &map::Map,
        ) -> Option<core_column::Integrality> {
            match var {
                gomory::Var::Column(id) => map.integrality(id),
                gomory::Var::Activity(row) => Some(self.activities.get(&row)?.integrality()),
            }
        }

        pub(crate) fn range(
            &self,
            var: gomory::Var,
            boxes: &boxes::Boxes,
        ) -> Option<((i64, i64), engine_column::Steering)> {
            match var {
                gomory::Var::Column(id) => boxes
                    .column(id)
                    .map(|range| ((range.lower(), range.upper()), boxes.column_steering(id))),
                gomory::Var::Activity(row) => {
                    let activity = self.activities.get(&row)?;
                    Some((
                        (activity.lower(), activity.upper()),
                        boxes.row_steering(row),
                    ))
                }
            }
        }

        pub(crate) fn value(&self, var: gomory::Var, point: &vertex::Vertex) -> f64 {
            match var {
                gomory::Var::Column(id) => point.value(id),
                gomory::Var::Activity(row) => self
                    .activities
                    .get(&row)
                    .map_or(0.0, |activity| activity.value(point)),
            }
        }

        pub(crate) fn read(&self) -> u64 {
            self.activities
                .values()
                .map(|activity| activity.terms().len() as u64 + 1)
                .sum()
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Activity {
        terms: Vec<(column::Id, i64)>,
        range: domain::Interval,
        integrality: core_column::Integrality,
        divisor: i64,
        lower: i64,
        upper: i64,
    }

    impl Activity {
        pub(crate) fn new(
            terms: &[(column::Id, i64)],
            range: domain::Interval,
            map: &map::Map,
        ) -> Result<Activity, gomory::Skip> {
            let integer = !terms.is_empty()
                && terms
                    .iter()
                    .all(|(id, _)| map.integrality(*id) == Some(core_column::Integrality::Integer));
            let divisor = match integer {
                true => terms
                    .iter()
                    .fold(0_i64, |divisor, (_, value)| Activity::gcd(divisor, *value)),
                false => 1,
            };
            if divisor <= 0 {
                return Err(gomory::Skip::OverflowBase);
            }
            let wide = i128::from(divisor);
            let lower = i64::try_from(-(-i128::from(range.lower())).div_euclid(wide))
                .map_err(|_| gomory::Skip::OverflowBase)?;
            let upper = i64::try_from(i128::from(range.upper()).div_euclid(wide))
                .map_err(|_| gomory::Skip::OverflowBase)?;
            if lower > upper {
                return Err(gomory::Skip::EmptyBox);
            }

            Ok(Activity {
                terms: terms.to_vec(),
                range,
                integrality: match integer {
                    true => core_column::Integrality::Integer,
                    false => core_column::Integrality::Continuous,
                },
                divisor,
                lower,
                upper,
            })
        }

        pub(crate) fn terms(&self) -> &[(column::Id, i64)] {
            &self.terms
        }

        pub(crate) fn range(&self) -> domain::Interval {
            self.range
        }

        pub(crate) fn integrality(&self) -> core_column::Integrality {
            self.integrality
        }

        pub(crate) fn divisor(&self) -> i64 {
            self.divisor
        }

        pub(crate) fn lower(&self) -> i64 {
            self.lower
        }

        pub(crate) fn upper(&self) -> i64 {
            self.upper
        }

        pub(crate) fn value(&self, point: &vertex::Vertex) -> f64 {
            self.terms
                .iter()
                .map(|(id, value)| *value as f64 * point.value(*id))
                .sum::<f64>()
                / self.divisor as f64
        }

        fn gcd(left: i64, right: i64) -> i64 {
            i64::try_from(milp_exact::integer::gcd_i64(left, right)).unwrap_or(0)
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Measure<'a> {
        boxes: &'a boxes::Boxes,
        rows: &'a gomory::RowMap<'a>,
        sittings: &'a pass::Sittings,
        point: &'a vertex::Vertex,
        limit: i128,
    }

    impl<'a> Measure<'a> {
        pub(crate) fn new(
            boxes: &'a boxes::Boxes,
            rows: &'a gomory::RowMap<'a>,
            sittings: &'a pass::Sittings,
            point: &'a vertex::Vertex,
            limit: i128,
        ) -> Measure<'a> {
            Measure {
                boxes,
                rows,
                sittings,
                point,
                limit,
            }
        }

        pub(crate) fn complements(
            &self,
            base: &ActivityBase,
        ) -> Result<BTreeMap<gomory::Var, mir::Shift>, gomory::Skip> {
            base.terms()
                .map(|(var, _)| Ok((var, self.shift(base, var)?)))
                .collect()
        }

        pub(crate) fn shift(
            &self,
            base: &ActivityBase,
            var: gomory::Var,
        ) -> Result<mir::Shift, gomory::Skip> {
            let ((lower, upper), steering) =
                base.range(var, self.boxes).ok_or(gomory::Skip::Unbounded)?;
            let is_cut = match var {
                gomory::Var::Activity(row) => self
                    .rows
                    .get(&row)
                    .is_some_and(|listed| listed.origin() == lp_row::Origin::Cut),
                gomory::Var::Column(_) => false,
            };
            // A nonbasic sitting at a side that only steers sits at no bound: the tableau row it is
            // in rests on nothing a proof may read there, so the base is refused.
            match self.sittings.of(var) {
                gomory::Sitting::Lower(_) if steering.lower || is_cut => {
                    return Err(gomory::Skip::Unbounded);
                }
                gomory::Sitting::Upper(_) if steering.upper => return Err(gomory::Skip::Unbounded),
                gomory::Sitting::Lower(_) | gomory::Sitting::Upper(_) | gomory::Sitting::Basic => {}
            }
            if is_cut && !matches!(self.sittings.of(var), gomory::Sitting::Upper(_)) {
                return Err(gomory::Skip::Unbounded);
            }
            let usable_lower = !is_cut && !steering.lower && i128::from(lower).abs() < self.limit;
            let usable_upper = !steering.upper && i128::from(upper).abs() < self.limit;
            let scale = match var {
                gomory::Var::Activity(row) => {
                    base.activity(row).map_or(1, |activity| activity.divisor())
                }
                gomory::Var::Column(_) => 1,
            };
            let at = |bound: i64, engine: i64| {
                i128::from(bound) * i128::from(scale) == i128::from(engine)
            };

            match (self.sittings.of(var), usable_lower, usable_upper) {
                (_, false, false) => Err(gomory::Skip::Unbounded),
                (gomory::Sitting::Lower(engine), true, _) if at(lower, engine) => {
                    Ok(mir::Shift::Lower(lower))
                }
                (gomory::Sitting::Upper(engine), _, true) if at(upper, engine) => {
                    Ok(mir::Shift::Upper(upper))
                }
                (_, true, false) => Ok(mir::Shift::Lower(lower)),
                (_, false, true) => Ok(mir::Shift::Upper(upper)),
                (_, true, true) => Ok(mir::Shift::nearer(
                    lower,
                    upper,
                    base.value(var, self.point),
                )),
            }
        }
    }
}
pub(crate) mod multipliers {
    //! Gomory candidate scoring and bounded-bit integer multiplier rounding.
    //!
    //! # References
    //!
    //! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols, N. Natraj (1996). Gomory cuts revisited. Operations Research Letters 19(1):1-9.
    //! - Gérard Cornuéjols, François Margot, Giacomo Nannicini (2013). On the safety of Gomory cut generators. Mathematical Programming Computation 5(4):345-395.
    //! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.

    use std::collections::{BTreeMap, BTreeSet};

    use milp_simplex::{row, tableau};

    use crate::cut::gomory::{self, base, settings};
    use crate::lp::row as lp_row;
    use crate::lp::{boxes, map, vertex};
    use crate::model::column;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Multipliers {
        multipliers: Vec<(row::Id, i64)>,
        zeroed: gomory::Zeroed,
    }

    impl Multipliers {
        // Intermediate tableau-row accumulation runs in exact `i128` before GMI rounding and GCD
        // reduction; `Derivation::cut` and `Fit::admits` still enforce exact `i64` engine limits.
        const COEFFICIENT_BITS: i64 = 62;
        const LEAST_BITS: i64 = 8;

        pub(crate) fn new(
            inverse: &[(row::Id, f64)],
            own: Option<row::Id>,
            rows: &gomory::RowMap<'_>,
            basic: &BTreeSet<row::Id>,
            boxes: &boxes::Boxes,
            settings: &settings::Settings,
        ) -> Result<Multipliers, gomory::Skip> {
            if inverse.iter().any(|(_, value)| !value.is_finite()) {
                return Err(gomory::Skip::NonFinite);
            }

            let mapped: Vec<(row::Id, f64, f64)> = inverse
                .iter()
                .filter_map(|(id, value)| {
                    let row = rows.get(id)?;
                    let largest = row
                        .terms()
                        .iter()
                        .map(|(_, coefficient)| coefficient.unsigned_abs())
                        .max()
                        .unwrap_or(0);
                    Some((*id, *value, value.abs() * largest as f64))
                })
                .collect();
            let unmapped = (inverse.len() - mapped.len()) as u64;
            let problem: Vec<(row::Id, f64, f64)> = mapped
                .iter()
                .copied()
                .filter(|(id, ..)| {
                    rows.get(id).is_some_and(|row| match row.origin() {
                        lp_row::Origin::Problem(_) => true,
                        lp_row::Origin::Cut => {
                            boxes.row(*id).is_some()
                                && rows.record_of(id).is_some()
                                && rows.compatible_with(row, boxes)
                        }
                    })
                })
                .collect();
            let cut_rows = (mapped.len() - problem.len()) as u64;
            let free: Vec<(row::Id, f64, f64)> = problem
                .iter()
                .copied()
                .filter(|(id, ..)| Some(*id) == own || !basic.contains(id))
                .collect();
            let basic_count = (problem.len() - free.len()) as u64;
            let largest = free.iter().map(|(.., scaled)| *scaled).fold(0.0, f64::max);
            if largest <= 0.0 {
                return Err(gomory::Skip::Zero);
            }
            let floor = settings.min_weight.approximate() * largest;
            let kept: Vec<(row::Id, f64, f64)> = free
                .iter()
                .copied()
                .filter(|(id, _, scaled)| Some(*id) == own || *scaled > floor)
                .collect();
            let floored = (free.len() - kept.len()) as u64;
            if kept.is_empty() {
                return Err(gomory::Skip::Zero);
            }
            let smallest = kept
                .iter()
                .map(|(.., scaled)| *scaled)
                .fold(f64::INFINITY, f64::min);
            if largest > settings.weight_range.approximate() * smallest {
                return Err(gomory::Skip::WeightRange);
            }

            let bits = Multipliers::bits(&kept, rows, settings)?;
            let top = kept
                .iter()
                .map(|(_, value, _)| value.abs())
                .fold(0.0, f64::max);
            let exponent =
                i32::try_from(bits).map_err(|_| gomory::Skip::Bits)? - top.log2().ceil() as i32;
            let scale = 2.0_f64.powi(exponent);
            let multipliers = kept
                .iter()
                .map(|(id, value, _)| Ok((*id, Multipliers::whole(value * scale)?)))
                .collect::<Result<Vec<(row::Id, i64)>, gomory::Skip>>()?
                .into_iter()
                .filter(|(_, multiplier)| *multiplier != 0)
                .collect();

            Ok(Multipliers {
                multipliers,
                zeroed: gomory::Zeroed {
                    unmapped,
                    cut_rows,
                    basic: basic_count,
                    floor: floored,
                },
            })
        }

        pub(crate) fn multipliers(&self) -> &[(row::Id, i64)] {
            &self.multipliers
        }

        pub(crate) fn zeroed(&self) -> gomory::Zeroed {
            self.zeroed
        }

        fn bits(
            kept: &[(row::Id, f64, f64)],
            rows: &gomory::RowMap<'_>,
            settings: &settings::Settings,
        ) -> Result<i64, gomory::Skip> {
            let mut sums: BTreeMap<usize, u128> = BTreeMap::new();
            for (id, ..) in kept {
                for (column, value) in rows.get(id).map_or(&[][..], |row| row.terms()) {
                    let sum = sums.entry(column.slot()).or_insert(0);
                    *sum = sum.saturating_add(u128::from(value.unsigned_abs()));
                }
            }
            let widest = sums.values().copied().max().unwrap_or(1).max(1);
            let width = i64::from(u128::BITS - (widest - 1).leading_zeros());
            let fit = Multipliers::COEFFICIENT_BITS - i64::from(settings.fit_margin.get()) - width;
            let bits = i64::from(settings.multiplier_bits.get()).min(fit);
            if bits < Multipliers::LEAST_BITS {
                return Err(gomory::Skip::Bits);
            }

            Ok(bits)
        }

        fn whole(value: f64) -> Result<i64, gomory::Skip> {
            let rounded = value.round();
            match rounded.is_finite() && rounded.abs() < 9.0e15 {
                true => Ok(rounded as i64),
                false => Err(gomory::Skip::OverflowBase),
            }
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct CandidateInput<'a> {
        pub(crate) map: &'a map::Map,
        pub(crate) rows: &'a gomory::RowMap<'a>,
        pub(crate) boxes: &'a boxes::Boxes,
        pub(crate) point: &'a vertex::Vertex,
        pub(crate) away: f64,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Candidate {
        position: u32,
        var: gomory::Var,
        score: f64,
    }

    impl Candidate {
        pub(crate) fn of(
            position: u32,
            basic: tableau::Basic,
            weight: Option<f64>,
            input: &CandidateInput<'_>,
        ) -> Option<Candidate> {
            let (var, value) = match basic {
                tableau::Basic::Column(col) => {
                    let id = crate::lp::column::Id::new(col);
                    if input.map.integrality(id) != Some(column::Integrality::Integer) {
                        return None;
                    }
                    (gomory::Var::Column(id), input.point.value(id))
                }
                tableau::Basic::Logical(id) => {
                    let row = input
                        .rows
                        .get(&id)
                        .filter(|row| matches!(row.origin(), crate::lp::row::Origin::Problem(_)))?;
                    let activity =
                        base::Activity::new(row.terms(), input.boxes.row(id)?, input.map).ok()?;
                    if activity.integrality() != column::Integrality::Integer {
                        return None;
                    }
                    (gomory::Var::Activity(id), activity.value(input.point))
                }
            };
            let fraction = value - value.floor();
            if !(fraction >= input.away && fraction <= 1.0 - input.away) {
                return None;
            }
            let spread = fraction * (1.0 - fraction);
            let score = match weight.filter(|weight| weight.is_finite() && *weight > 0.0) {
                Some(weight) => spread / weight,
                None => spread,
            };

            Some(Candidate {
                position,
                var,
                score,
            })
        }

        pub(crate) fn position(&self) -> u32 {
            self.position
        }

        pub(crate) fn var(&self) -> gomory::Var {
            self.var
        }

        pub(crate) fn score(&self) -> f64 {
            self.score
        }

        pub(crate) fn own(&self) -> Option<row::Id> {
            match self.var {
                gomory::Var::Activity(id) => Some(id),
                gomory::Var::Column(_) => None,
            }
        }
    }
}
pub(crate) mod pass {
    //! Step a Gomory tableau pass in grain-sized increments over one view with sitting and counter state, because deterministic slicing must pause between candidates without re-reading.

    use std::collections::{BTreeMap, BTreeSet};

    use milp_simplex::{basis, bound, engine, row, tableau};

    use crate::control::work;
    use crate::cut;
    use crate::cut::gomory::{self, multipliers, settings};
    use crate::lp::{boxes, column, formulation, vertex};

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Derived {
        pub(crate) candidate: multipliers::Candidate,
        pub(crate) cut: Result<cut::Cut, gomory::Skip>,
        pub(crate) zeroed: gomory::Zeroed,
        pub(crate) read: u64,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Pass {
        reading: Reading,
        derived: Vec<Derived>,
        touched: u64,
        engine: work::Units,
        read: u64,
        steps: u64,
        largest: work::Units,
    }

    impl Pass {
        pub(crate) fn new(reading: Reading) -> Pass {
            Pass {
                reading,
                derived: Vec::new(),
                touched: 0,
                engine: work::Units::new(0),
                read: 0,
                steps: 0,
                largest: work::Units::new(0),
            }
        }

        pub(crate) fn reading(&self) -> &Reading {
            &self.reading
        }

        pub(crate) fn fresh(&self) -> bool {
            self.steps == 0
        }

        pub(crate) fn rest(&self) -> &[multipliers::Candidate] {
            self.reading
                .candidates()
                .get(self.derived.len()..)
                .unwrap_or_default()
        }

        pub(crate) fn rate(&self) -> Option<u64> {
            self.engine.get().checked_div(self.read)
        }

        pub(crate) fn stepped(
            self,
            derived: Vec<Derived>,
            rows: u64,
            touched: u64,
            engine: work::Units,
            work: work::Units,
        ) -> Pass {
            Pass {
                derived: self.derived.into_iter().chain(derived).collect(),
                touched: self.touched.saturating_add(touched),
                engine: self.engine.add(engine),
                read: self.read.saturating_add(rows),
                steps: self.steps.saturating_add(1),
                largest: self.largest.max(work),
                ..self
            }
        }

        pub(crate) fn done(&self) -> bool {
            self.rest().is_empty()
        }

        pub(crate) fn counts(&self) -> Counts {
            Counts::new(
                &self.reading,
                &self.derived,
                self.touched,
                (self.steps, self.largest),
            )
        }

        pub(crate) fn into_cuts(self) -> Vec<cut::Cut> {
            self.derived
                .into_iter()
                .filter_map(|entry| entry.cut.ok())
                .collect()
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Counts {
        columns: u64,
        logicals: u64,
        tried: u64,
        zeroed: gomory::Zeroed,
        skipped: BTreeMap<gomory::Skip, u64>,
        empty: Vec<u32>,
        derived: u64,
        touched: u64,
        steps: u64,
        largest: work::Units,
    }

    impl Counts {
        pub(crate) fn new(
            read: &Reading,
            derived: &[Derived],
            touched: u64,
            (steps, largest): (u64, work::Units),
        ) -> Counts {
            let (columns, logicals) = read.found();
            let zeroed = derived
                .iter()
                .fold(gomory::Zeroed::default(), |sum, entry| {
                    sum.add(entry.zeroed)
                });
            let skipped = derived
                .iter()
                .filter_map(|entry| entry.cut.as_ref().err())
                .fold(BTreeMap::new(), |mut skipped, skip| {
                    *skipped.entry(*skip).or_insert(0) += 1;
                    skipped
                });
            let empty = derived
                .iter()
                .filter(|entry| entry.cut.as_ref().err() == Some(&gomory::Skip::EmptyBox))
                .filter_map(|entry| match entry.candidate.var() {
                    gomory::Var::Activity(id) => Some(id.get()),
                    gomory::Var::Column(_) => None,
                })
                .collect();
            Counts {
                columns,
                logicals,
                tried: derived.len() as u64,
                zeroed,
                skipped,
                empty,
                derived: derived.iter().filter(|entry| entry.cut.is_ok()).count() as u64,
                touched,
                steps,
                largest,
            }
        }

        pub(crate) fn skipped(&self, skip: gomory::Skip) -> u64 {
            self.skipped.get(&skip).copied().unwrap_or(0)
        }

        pub(crate) fn show(&self) {
            let skipped = |skip| self.skipped(skip);
            tracing::debug!(
                family = crate::cut::Family::Gomory.name(),
                touched = self.touched,
                columns = self.columns,
                logicals = self.logicals,
                tried = self.tried,
                unmapped = self.zeroed.unmapped,
                cut_rows = self.zeroed.cut_rows,
                basic = self.zeroed.basic,
                floor = self.zeroed.floor,
                unread = skipped(gomory::Skip::Unread),
                nonfinite = skipped(gomory::Skip::NonFinite),
                zero = skipped(gomory::Skip::Zero),
                one_row = skipped(gomory::Skip::OneRow),
                weight_range = skipped(gomory::Skip::WeightRange),
                bits = skipped(gomory::Skip::Bits),
                overflow_base = skipped(gomory::Skip::OverflowBase),
                empty_box = skipped(gomory::Skip::EmptyBox),
                empty_rows = ?self.empty,
                unbounded = skipped(gomory::Skip::Unbounded),
                divisor_zero = skipped(gomory::Skip::DivisorZero),
                window = skipped(gomory::Skip::Window),
                overflow_round = skipped(gomory::Skip::OverflowRound),
                overflow_fit = skipped(gomory::Skip::OverflowFit),
                range = skipped(gomory::Skip::Range),
                support = skipped(gomory::Skip::Support),
                efficacy = skipped(gomory::Skip::Efficacy),
                derived = self.derived,
                steps = self.steps,
                largest = self.largest.get(),
                "separated"
            );
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Reading {
        candidates: Vec<multipliers::Candidate>,
        sittings: Sittings,
        basic: BTreeSet<row::Id>,
        found: (u64, u64),
        read: u64,
    }

    impl Reading {
        pub(crate) fn read(
            engine: &mut engine::Engine,
            formulation: &formulation::Formulation,
            boxes: &boxes::Boxes,
            point: &vertex::Vertex,
            settings: &settings::Settings,
        ) -> Option<Reading> {
            let (columns, ranges) = Sittings::bounds(engine, formulation);
            let tableau = engine.tableau()?;
            let header = tableau.header();
            let rows = gomory::RowMap::from_rows(formulation.rows());
            let sittings = Sittings::read(&tableau, formulation, &columns, &ranges);
            let basic: BTreeSet<row::Id> = header
                .iter()
                .filter_map(|(_, basic)| match basic {
                    tableau::Basic::Logical(id) => Some(*id),
                    tableau::Basic::Column(_) => None,
                })
                .collect();
            let map = formulation.map();
            let input = multipliers::CandidateInput {
                map,
                rows: &rows,
                boxes,
                point,
                away: settings.away.approximate(),
            };
            let mut found: Vec<(milp_simplex::tableau::Position<'_>, multipliers::Candidate)> =
                header
                    .iter()
                    .filter_map(|(position, basic)| {
                        let candidate = multipliers::Candidate::of(
                            position.get(),
                            *basic,
                            tableau.edge_weight(position),
                            &input,
                        )?;
                        Some((*position, candidate))
                    })
                    .collect();
            let columns_found = found
                .iter()
                .filter(|(_, candidate)| matches!(candidate.var(), gomory::Var::Column(_)))
                .count() as u64;
            let logicals_found = found.len() as u64 - columns_found;
            found.sort_by(|(_, left), (_, right)| {
                right
                    .score()
                    .total_cmp(&left.score())
                    .then(left.position().cmp(&right.position()))
            });
            found.truncate(usize::try_from(settings.candidates.get()).unwrap_or(usize::MAX));

            let read = header.len() as u64;

            Some(Reading {
                candidates: found.into_iter().map(|(_, candidate)| candidate).collect(),
                sittings,
                basic,
                found: (columns_found, logicals_found),
                read,
            })
        }

        #[cfg(test)]
        pub(crate) fn rows(
            &self,
            engine: &mut engine::Engine,
        ) -> Vec<(multipliers::Candidate, Option<Vec<(row::Id, f64)>>)> {
            let Some(mut view) = gomory::View::open(engine) else {
                return self
                    .candidates
                    .iter()
                    .map(|candidate| (*candidate, None))
                    .collect();
            };
            let mut out: Vec<(row::Id, f64)> = Vec::new();

            self.candidates
                .iter()
                .map(|candidate| (*candidate, view.row(candidate, &mut out)))
                .collect()
        }

        pub(crate) fn candidates(&self) -> &[multipliers::Candidate] {
            &self.candidates
        }

        pub(crate) fn sittings(&self) -> &Sittings {
            &self.sittings
        }

        pub(crate) fn basic(&self) -> &BTreeSet<row::Id> {
            &self.basic
        }

        pub(crate) fn found(&self) -> (u64, u64) {
            self.found
        }

        pub(crate) fn entries(&self) -> u64 {
            self.read
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Sittings {
        columns: Vec<gomory::Sitting>,
        rows: BTreeMap<row::Id, gomory::Sitting>,
    }

    impl Sittings {
        pub(crate) fn bounds(
            engine: &engine::Engine,
            formulation: &formulation::Formulation,
        ) -> (Vec<Option<(i64, i64)>>, BTreeMap<row::Id, (i64, i64)>) {
            let columns = formulation
                .map()
                .columns()
                .map(|(id, _)| {
                    engine
                        .bounds(bound::Target::Column(id.column()))
                        .map(|bounds| (bounds.lower(), bounds.upper()))
                })
                .collect();
            let rows = formulation
                .rows()
                .iter()
                .filter_map(|row| {
                    let bounds = engine.bounds(bound::Target::Row(row.id()))?;
                    Some((row.id(), (bounds.lower(), bounds.upper())))
                })
                .collect();

            (columns, rows)
        }

        pub(crate) fn read(
            tableau: &tableau::Tableau<'_>,
            formulation: &formulation::Formulation,
            columns: &[Option<(i64, i64)>],
            rows: &BTreeMap<row::Id, (i64, i64)>,
        ) -> Sittings {
            let sit = |status: Option<basis::Status>, bounds: Option<(i64, i64)>| match (
                status, bounds,
            ) {
                (Some(basis::Status::Lower), Some((lower, _))) => gomory::Sitting::Lower(lower),
                (Some(basis::Status::Upper), Some((_, upper))) => gomory::Sitting::Upper(upper),
                _ => gomory::Sitting::Basic,
            };

            Sittings {
                columns: formulation
                    .map()
                    .columns()
                    .map(|(id, _)| {
                        sit(
                            tableau.status(id.column()),
                            columns.get(id.slot()).copied().flatten(),
                        )
                    })
                    .collect(),
                rows: formulation
                    .rows()
                    .iter()
                    .map(|row| {
                        (
                            row.id(),
                            sit(tableau.row_status(row.id()), rows.get(&row.id()).copied()),
                        )
                    })
                    .collect(),
            }
        }

        #[cfg(test)]
        pub(crate) fn new(
            columns: Vec<gomory::Sitting>,
            rows: BTreeMap<row::Id, gomory::Sitting>,
        ) -> Sittings {
            Sittings { columns, rows }
        }

        pub(crate) fn of(&self, var: gomory::Var) -> gomory::Sitting {
            match var {
                gomory::Var::Column(id) => self.column(id),
                gomory::Var::Activity(row) => self
                    .rows
                    .get(&row)
                    .copied()
                    .unwrap_or(gomory::Sitting::Basic),
            }
        }

        fn column(&self, id: column::Id) -> gomory::Sitting {
            self.columns
                .get(id.slot())
                .copied()
                .unwrap_or(gomory::Sitting::Basic)
        }
    }
}
pub(crate) mod replay {
    //! Gomory trace replay and split-disjunction certificate checking.
    //!
    //! # References
    //!
    //! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::cut;
    use crate::cut::exact;
    use crate::cut::gomory::{self, base, trace};
    use crate::cut::mir::{self, gmi};
    #[cfg(any(test, feature = "testing"))]
    use crate::lp::column as lp_column;
    use crate::lp::row as lp_row;
    use crate::lp::{boxes, map};
    use crate::model::column;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct ReplayedCut {
        pub(crate) measured: Vec<(gomory::Var, i128)>,
        pub(crate) right: i128,
        pub(crate) row: exact::Derivation,
        pub(crate) cut: Option<cut::Cut>,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Replay<'a> {
        rows: &'a gomory::RowMap<'a>,
        boxes: &'a boxes::Boxes,
        map: &'a map::Map,
    }

    impl<'a> Replay<'a> {
        pub(crate) fn new(
            rows: &'a gomory::RowMap<'a>,
            boxes: &'a boxes::Boxes,
            map: &'a map::Map,
        ) -> Replay<'a> {
            Replay { rows, boxes, map }
        }

        pub(crate) fn admitted(&self, trace: &trace::MirTrace) -> bool {
            let rows = trace.multipliers().iter().all(|(id, _)| {
                self.rows.get(id).is_some_and(|row| match row.origin() {
                    lp_row::Origin::Problem(_) => true,
                    lp_row::Origin::Cut => {
                        trace.record_for(*id).is_some()
                            && self.rows.compatible_with(row, self.boxes)
                    }
                })
            });
            let named: Vec<row::Id> = trace.multipliers().iter().map(|(id, _)| *id).collect();
            let boxed: Vec<row::Id> = trace.boxes().iter().map(|(id, ..)| *id).collect();
            let boxes = named == boxed
                && trace.boxes().iter().all(|(id, range, source)| {
                    *source == trace::Source::Boxes(self.boxes.validity())
                        && self.boxes.row(*id) == Some(*range)
                });
            let activities: Option<BTreeMap<row::Id, base::Activity>> = trace
                .boxes()
                .iter()
                .map(|(id, range, _)| {
                    let row = self.rows.get(id)?;
                    Some((
                        *id,
                        base::Activity::new(row.terms(), *range, self.map).ok()?,
                    ))
                })
                .collect();
            let Some(activities) = activities else {
                return false;
            };
            let integral: Vec<(row::Id, i64)> = activities
                .iter()
                .filter(|(_, activity)| activity.integrality() == column::Integrality::Integer)
                .map(|(id, activity)| (*id, activity.divisor()))
                .collect();
            let bounds = trace.complement().iter().all(|(var, shift)| {
                let is_cut = match var {
                    gomory::Var::Activity(id) => self
                        .rows
                        .get(id)
                        .is_some_and(|row| row.origin() == lp_row::Origin::Cut),
                    gomory::Var::Column(_) => false,
                };
                if is_cut && matches!(shift, mir::Shift::Lower(_)) {
                    return false;
                }
                let range = match var {
                    gomory::Var::Column(id) => self
                        .boxes
                        .column(*id)
                        .map(|range| (range.lower(), range.upper())),
                    gomory::Var::Activity(id) => activities
                        .get(id)
                        .map(|activity| (activity.lower(), activity.upper())),
                };
                match (range, shift) {
                    (Some((lower, _)), mir::Shift::Lower(bound)) => lower == *bound,
                    (Some((_, upper)), mir::Shift::Upper(bound)) => upper == *bound,
                    (None, _) => false,
                }
            });
            let relaxed = trace.relaxed().is_none_or(|relaxed| {
                relaxed.divisor() > 1
                    && relaxed.bounds().iter().all(|(col, side, val)| {
                        let Some((lower, upper)) = self.boxes.column_sides(*col) else {
                            return false;
                        };
                        let steering = self.boxes.column_steering(*col);
                        match side {
                            milp_simplex::bound::Side::Lower => {
                                !steering.lower && lower == column::Side::Finite(*val)
                            }
                            milp_simplex::bound::Side::Upper => {
                                !steering.upper && upper == column::Side::Finite(*val)
                            }
                        }
                    })
            });

            rows && boxes && integral == trace.integral() && bounds && relaxed
        }

        pub(crate) fn cut(&self, trace: &trace::MirTrace) -> Option<ReplayedCut> {
            let base =
                base::ActivityBase::new(trace.multipliers(), self.rows, self.boxes, self.map)
                    .ok()?;
            let complements: BTreeMap<gomory::Var, mir::Shift> =
                trace.complement().iter().copied().collect();
            let gmi = gmi::Gmi::new(&base, &complements, trace.candidate(), self.map).ok()?;
            if gmi.divisor() != trace.divisor() {
                return None;
            }
            let (measured, right, row) = gmi.round(&base, i128::from(trace.k())).ok()?;
            let cut = match trace.relaxed() {
                Some(relaxed) => {
                    row.apply_relaxed_trace(cut::Family::Gomory, self.map, self.boxes, relaxed)
                }
                None => row.cut(cut::Family::Gomory, self.map, self.boxes),
            };

            Some(ReplayedCut {
                measured,
                right,
                row,
                cut,
            })
        }
    }

    #[cfg(any(test, feature = "testing"))]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Certificate<'a> {
        rows: &'a gomory::RowMap<'a>,
        boxes: &'a boxes::Boxes,
        map: &'a map::Map,
    }

    #[cfg(any(test, feature = "testing"))]
    impl<'a> Certificate<'a> {
        pub(crate) fn new(
            rows: &'a gomory::RowMap<'a>,
            boxes: &'a boxes::Boxes,
            map: &'a map::Map,
        ) -> Certificate<'a> {
            Certificate { rows, boxes, map }
        }

        pub(crate) fn holds(
            &self,
            trace: &trace::MirTrace,
            measured: &[(gomory::Var, i128)],
            right: i128,
            row: &exact::Derivation,
        ) -> bool {
            self.measured(trace).unwrap_or(false)
                && self.split(trace, measured, right).unwrap_or(false)
                && self.written(trace, measured, right, row).unwrap_or(false)
        }

        fn split(
            &self,
            trace: &trace::MirTrace,
            measured: &[(gomory::Var, i128)],
            right: i128,
        ) -> Option<bool> {
            let gcds: BTreeMap<row::Id, i64> = trace.integral().iter().copied().collect();
            let mut base: BTreeMap<gomory::Var, i128> = BTreeMap::new();
            for (id, multiplier) in trace.multipliers() {
                let row = self.rows.get(id)?;
                for (column, value) in row.terms() {
                    let entry = base.entry(gomory::Var::Column(*column)).or_insert(0);
                    *entry = entry
                        .checked_add(i128::from(*multiplier).checked_mul(i128::from(*value))?)?;
                }
                let gcd = i128::from(gcds.get(id).copied().unwrap_or(1));
                let entry = base.entry(gomory::Var::Activity(*id)).or_insert(0);
                *entry = entry.checked_sub(i128::from(*multiplier).checked_mul(gcd)?)?;
            }
            let complements: BTreeMap<gomory::Var, mir::Shift> =
                trace.complement().iter().copied().collect();
            let mut measured_base: BTreeMap<gomory::Var, i128> = BTreeMap::new();
            let mut upper: i128 = 0;
            for (var, value) in base.iter().filter(|(_, value)| **value != 0) {
                let (coefficient, constant) = match complements.get(var)? {
                    mir::Shift::Lower(lower) => (*value, value.checked_mul(i128::from(*lower))?),
                    mir::Shift::Upper(top) => {
                        (value.checked_neg()?, value.checked_mul(i128::from(*top))?)
                    }
                };
                upper = upper.checked_sub(constant)?;
                measured_base.insert(*var, coefficient);
            }
            let own = measured_base.get(&trace.candidate()).copied()?;
            let sign = own.signum();
            let k = i128::from(trace.k());
            let divisor = trace.divisor();
            if own.checked_abs()? != divisor || divisor <= 0 || k <= 0 {
                return Some(false);
            }
            let scaled: BTreeMap<gomory::Var, i128> = measured_base
                .iter()
                .map(|(var, value)| Some((*var, value.checked_mul(sign)?.checked_mul(k)?)))
                .collect::<Option<_>>()?;
            let upper = upper.checked_mul(sign)?.checked_mul(k)?;
            let remainder = upper.rem_euclid(divisor);
            let quotient = upper.div_euclid(divisor);
            if remainder == 0 {
                return Some(false);
            }
            let keep = divisor - remainder;
            let integer = |var: &gomory::Var| match var {
                gomory::Var::Column(id) => {
                    self.map.integrality(*id) == Some(column::Integrality::Integer)
                }
                gomory::Var::Activity(id) => gcds.contains_key(id),
            };
            let cut: BTreeMap<gomory::Var, i128> = measured.iter().copied().collect();
            let vars: Vec<gomory::Var> = scaled.keys().chain(cut.keys()).copied().collect();

            let first = vars.iter().try_fold(true, |holds, var| {
                let c = scaled.get(var).copied().unwrap_or(0);
                let pi = match integer(var) {
                    true => c.div_euclid(divisor) + i128::from(c.rem_euclid(divisor) > remainder),
                    false => 0,
                };
                let alpha = cut.get(var).copied().unwrap_or(0);
                let one = keep.checked_mul(pi)? >= alpha;
                let two = c.checked_sub(remainder.checked_mul(pi)?)? >= alpha;
                Some(holds && one && two)
            })?;
            let first_right = keep.checked_mul(quotient)? <= right;
            let second_right =
                upper.checked_sub(remainder.checked_mul(quotient.checked_add(1)?)?)? <= right;

            Some(first && first_right && second_right && self.integral(trace))
        }

        fn measured(&self, trace: &trace::MirTrace) -> Option<bool> {
            let gcds: BTreeMap<row::Id, i64> = trace.integral().iter().copied().collect();
            trace
                .complement()
                .iter()
                .try_fold(true, |holds, (var, shift)| {
                    let (range, gcd, steering, is_cut) = match var {
                        gomory::Var::Column(id) => (
                            self.boxes.column(*id)?,
                            1,
                            self.boxes.column_steering(*id),
                            false,
                        ),
                        gomory::Var::Activity(id) => (
                            self.boxes.row(*id)?,
                            i128::from(gcds.get(id).copied().unwrap_or(1)),
                            self.boxes.row_steering(*id),
                            self.rows
                                .get(id)
                                .is_some_and(|row| row.origin() == lp_row::Origin::Cut),
                        ),
                    };
                    let within = match shift {
                        mir::Shift::Lower(lower) => {
                            !is_cut
                                && !steering.lower
                                && i128::from(*lower).checked_sub(1)?.checked_mul(gcd)?
                                    < i128::from(range.lower())
                        }
                        mir::Shift::Upper(upper) => {
                            !steering.upper
                                && i128::from(*upper).checked_add(1)?.checked_mul(gcd)?
                                    > i128::from(range.upper())
                        }
                    };
                    Some(holds && within)
                })
        }

        fn integral(&self, trace: &trace::MirTrace) -> bool {
            trace.integral().iter().all(|(id, gcd)| {
                *gcd > 0
                    && self.rows.get(id).is_some_and(|row| {
                        row.terms().iter().all(|(col, value)| {
                            self.map.integrality(*col) == Some(column::Integrality::Integer)
                                && value % gcd == 0
                        })
                    })
            })
        }

        fn written(
            &self,
            trace: &trace::MirTrace,
            measured: &[(gomory::Var, i128)],
            right: i128,
            row: &exact::Derivation,
        ) -> Option<bool> {
            let gcds: BTreeMap<row::Id, i64> = trace.integral().iter().copied().collect();
            let complements: BTreeMap<gomory::Var, mir::Shift> =
                trace.complement().iter().copied().collect();
            let mut terms: BTreeMap<lp_column::Id, i128> = BTreeMap::new();
            let mut upper = right;
            for (var, alpha) in measured {
                let value = match complements.get(var)? {
                    mir::Shift::Lower(lower) => {
                        upper = upper.checked_add(alpha.checked_mul(i128::from(*lower))?)?;
                        *alpha
                    }
                    mir::Shift::Upper(top) => {
                        upper = upper.checked_sub(alpha.checked_mul(i128::from(*top))?)?;
                        alpha.checked_neg()?
                    }
                };
                let expanded: Vec<(lp_column::Id, i128)> = match var {
                    gomory::Var::Column(id) => vec![(*id, value)],
                    gomory::Var::Activity(id) => {
                        let gcd = gcds.get(id).copied().unwrap_or(1);
                        self.rows
                            .get(id)?
                            .terms()
                            .iter()
                            .map(|(col, coefficient)| {
                                Some((*col, value.checked_mul(i128::from(coefficient / gcd))?))
                            })
                            .collect::<Option<_>>()?
                    }
                };
                for (col, value) in expanded {
                    let entry = terms.entry(col).or_insert(0);
                    *entry = entry.checked_add(value)?;
                }
            }
            let written: Vec<(lp_column::Id, i128)> =
                terms.into_iter().filter(|(_, value)| *value != 0).collect();
            let submitted: Vec<(lp_column::Id, i128)> = row.terms().collect();
            let boxed = trace
                .boxes()
                .iter()
                .all(|(id, range, _)| self.boxes.row(*id) == Some(*range));

            Some(written == submitted && upper == row.upper() && boxed)
        }
    }
}

use std::collections::BTreeMap;

use milp_simplex::{column as engine_column, engine, row, tableau};

use crate::control::work;
use crate::cut::{self, separation};
use crate::lp::{self, boxes, column, vertex};

/// Outcome of a Gomory pass progress check on a trial copy of the node LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// The pass raised the bound as required and its cuts enter the node LP.
    Kept,
    /// The pass failed to raise the bound and its cuts are discarded before touching the node LP.
    Rejected,
}

impl Verdict {
    /// Returns a stable lowercase label for tracing diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Kept => "kept",
            Verdict::Rejected => "rejected",
        }
    }
}

// Gomory mixed-integer cuts from the rows of the engine's optimal tableau, one pass at the
// point the engine's last optimum gives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gomory<'a> {
    boxes: &'a boxes::Boxes,
    point: &'a vertex::Vertex,
    settings: settings::Settings,
    weights: work::Weights,
}

impl<'a> Gomory<'a> {
    pub(crate) fn new(
        boxes: &'a boxes::Boxes,
        point: &'a vertex::Vertex,
        settings: settings::Settings,
        weights: work::Weights,
    ) -> Gomory<'a> {
        Gomory {
            boxes,
            point,
            settings,
            weights,
        }
    }

    // One step of the pass, from where `pass` stands, none for a pass not yet begun, within
    // about `room`; the pass kept there while it goes on.
    pub(crate) fn step(
        &self,
        lp: &mut lp::NodeLp,
        pass: &mut Option<pass::Pass>,
        room: work::Units,
    ) -> Stepped {
        let before = lp.counters();
        let cut_records: BTreeMap<row::Id, cut::RowRef> = lp
            .formulation()
            .rows()
            .iter()
            .filter(|row| row.origin() == crate::lp::row::Origin::Cut)
            .filter_map(|row| Some((row.id(), lp.record_of(row.id())?)))
            .collect();
        let (current, derived, rows, touched, estimate) = {
            let (formulation, engine) = lp.parts();
            let current = match pass.take() {
                Some(current) => current,
                None => match pass::Reading::read(
                    engine,
                    formulation,
                    self.boxes,
                    self.point,
                    &self.settings,
                ) {
                    Some(read) => pass::Pass::new(read),
                    None => {
                        return Stepped::Done(separation::Separated::new(Vec::new(), 0));
                    }
                },
            };
            let lines = RowMap::from_formulation(formulation, cut_records);
            let attempt = attempt::Attempt::new(
                &lines,
                self.boxes,
                formulation.map(),
                self.point,
                current.reading(),
                &self.settings,
            );
            let mut derived = Vec::new();
            let mut touched = match current.fresh() {
                true => current.reading().entries(),
                false => 0,
            };
            let (mut rows, mut estimate) = (0, work::Units::new(0));
            match View::open(engine) {
                // Nothing changes the engine between a pass's steps, so this is an invariant
                // fault; the candidates left are skipped unread, which loses no validity.
                None => {
                    for candidate in current.rest() {
                        derived.push(pass::Derived {
                            candidate: *candidate,
                            cut: Err(Skip::Unread),
                            zeroed: Zeroed::default(),
                            read: 0,
                        });
                    }
                }
                Some(mut view) => {
                    if !current.fresh() {
                        touched = touched.saturating_add(view.positions());
                    }
                    let rate = current.rate().unwrap_or(0);
                    let guess = |rows: u64, touched: u64| {
                        work::Units::new(rate.saturating_mul(rows))
                            .add(self.weights.separation(touched))
                    };
                    let mut out: Vec<(row::Id, f64)> = Vec::new();
                    for candidate in current.rest() {
                        if rows > 0 && guess(rows, touched) >= room {
                            break;
                        }
                        let inverse = view.row(candidate, &mut out);
                        let (cut, zeroed, seen) = attempt.derive(candidate, inverse.as_deref());
                        let read = inverse.as_ref().map_or(0, |entries| entries.len() as u64);
                        let terms = cut.as_ref().map_or(0, |cut| cut.terms().len() as u64);
                        touched = touched
                            .saturating_add(read)
                            .saturating_add(seen)
                            .saturating_add(terms);
                        rows += 1;
                        derived.push(pass::Derived {
                            candidate: *candidate,
                            cut,
                            zeroed,
                            read: seen,
                        });
                    }
                    estimate = guess(rows, touched);
                }
            }

            (current, derived, rows, touched, estimate)
        };
        // Standing apart and set aside, the view's engine work is priced on its own and left out
        // of the slice's settlement, so the rest of the slice is priced as without the family.
        let apart = self.settings.limit.apart(self.settings.progress);
        let charged = match self.settings.aside.sets_aside(apart) {
            true => lp.set_aside(self.weights, before).work(),
            false => lp.charge(self.weights, before).work(),
        };
        let work = charged.add(self.weights.separation(touched));
        tracing::debug!(
            family = crate::cut::Family::Gomory.name(),
            candidates = rows,
            work = work.get(),
            estimate = estimate.get(),
            "stepped"
        );
        let current = current.stepped(derived, rows, touched, charged, work);

        if !current.done() {
            *pass = Some(current);
            return Stepped::Going(separation::Separated::charging(
                Vec::new(),
                touched,
                charged,
            ));
        }
        current.counts().show();

        Stepped::Done(separation::Separated::charging(
            current.into_cuts(),
            touched,
            charged,
        ))
    }

    // The whole pass in one step, as no grain splits it.
    #[cfg(test)]
    pub(crate) fn separate(&self, lp: &mut lp::NodeLp) -> separation::Separated {
        match self.step(lp, &mut None, work::Units::new(u64::MAX)) {
            Stepped::Done(separated) | Stepped::Going(separated) => separated,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Fit<'a> {
    boxes: &'a boxes::Boxes,
}

impl<'a> Fit<'a> {
    pub(crate) fn new(boxes: &'a boxes::Boxes) -> Fit<'a> {
        Fit { boxes }
    }

    pub(crate) fn admits(&self, cut: &cut::Cut) -> bool {
        let activity = cut
            .terms()
            .iter()
            .try_fold((0_i128, 0_i128), |(low, high), (id, value)| {
                let bounds = self.boxes.column(*id)?;
                let at_lower = i128::from(*value) * i128::from(bounds.lower());
                let at_upper = i128::from(*value) * i128::from(bounds.upper());
                Some((
                    low.saturating_add(at_lower.min(at_upper)),
                    high.saturating_add(at_lower.max(at_upper)),
                ))
            });
        let Some((low, high)) = activity else {
            return false;
        };
        let upper = i128::from(cut.upper()).min(high);
        let limit = i128::from(engine_column::Bounds::LIMIT);

        low <= upper && low.abs() <= limit && upper.abs() <= limit
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sitting {
    Basic,
    Lower(i64),
    Upper(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Skip {
    Unread,
    NonFinite,
    Zero,
    OneRow,
    WeightRange,
    Bits,
    OverflowBase,
    EmptyBox,
    Unbounded,
    DivisorZero,
    Window,
    OverflowRound,
    OverflowFit,
    Range,
    Support,
    Efficacy,
    Replay,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Stepped {
    Going(separation::Separated),
    Done(separation::Separated),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Var {
    Column(column::Id),
    Activity(row::Id),
}

pub(crate) struct View<'e> {
    tableau: tableau::Tableau<'e>,
    header: Vec<(tableau::Position<'e>, tableau::Basic)>,
}

impl<'e> View<'e> {
    pub(crate) fn open(engine: &'e mut engine::Engine) -> Option<View<'e>> {
        let tableau = engine.tableau()?;
        let header = tableau.header();

        Some(View { tableau, header })
    }

    pub(crate) fn positions(&self) -> u64 {
        self.header.len() as u64
    }

    pub(crate) fn row(
        &mut self,
        candidate: &multipliers::Candidate,
        out: &mut Vec<(row::Id, f64)>,
    ) -> Option<Vec<(row::Id, f64)>> {
        let at = self
            .header
            .binary_search_by_key(&candidate.position(), |(position, _)| position.get())
            .ok()?;
        let (position, _) = self.header.get(at)?;
        self.tableau.inverse_row(position, out).ok()?;

        Some(out.clone())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Zeroed {
    pub(crate) unmapped: u64,
    pub(crate) cut_rows: u64,
    pub(crate) basic: u64,
    pub(crate) floor: u64,
}

impl Zeroed {
    pub(crate) fn add(self, other: Zeroed) -> Zeroed {
        Zeroed {
            unmapped: self.unmapped.saturating_add(other.unmapped),
            cut_rows: self.cut_rows.saturating_add(other.cut_rows),
            basic: self.basic.saturating_add(other.basic),
            floor: self.floor.saturating_add(other.floor),
        }
    }
}

// O(1) slice lookup by `row::Id::get()` when row identifiers are dense, falling back to `BTreeMap`
// if a synthetic set carries large identifier gaps.
#[derive(Clone, Debug)]
pub(crate) struct RowMap<'a> {
    dense: Vec<Option<&'a crate::lp::row::Row>>,
    sparse: BTreeMap<row::Id, &'a crate::lp::row::Row>,
    records: BTreeMap<row::Id, cut::RowRef>,
    lineage: Option<&'a crate::space::node::Lineage>,
}

impl<'a> RowMap<'a> {
    pub(crate) fn from_rows(rows: &'a [crate::lp::row::Row]) -> RowMap<'a> {
        RowMap::build(rows, BTreeMap::new(), None)
    }

    pub(crate) fn from_formulation(
        formulation: &'a crate::lp::formulation::Formulation,
        records: BTreeMap<row::Id, cut::RowRef>,
    ) -> RowMap<'a> {
        RowMap::build(formulation.rows(), records, Some(formulation.lineage()))
    }

    fn build(
        rows: &'a [crate::lp::row::Row],
        records: BTreeMap<row::Id, cut::RowRef>,
        lineage: Option<&'a crate::space::node::Lineage>,
    ) -> RowMap<'a> {
        if rows.is_empty() {
            return RowMap {
                dense: Vec::new(),
                sparse: BTreeMap::new(),
                records,
                lineage,
            };
        }
        let max_slot = rows
            .iter()
            .map(|row| usize::try_from(row.id().get()).unwrap_or(usize::MAX))
            .max()
            .unwrap_or(0);
        if max_slot < rows.len().saturating_mul(4).saturating_add(64) {
            let mut dense = vec![None; max_slot.saturating_add(1)];
            for row in rows {
                let slot = usize::try_from(row.id().get()).unwrap_or(usize::MAX);
                if let Some(entry) = dense.get_mut(slot) {
                    *entry = Some(row);
                }
            }
            return RowMap {
                dense,
                sparse: BTreeMap::new(),
                records,
                lineage,
            };
        }

        RowMap {
            dense: Vec::new(),
            sparse: rows.iter().map(|row| (row.id(), row)).collect(),
            records,
            lineage,
        }
    }

    pub(crate) fn get(&self, id: &row::Id) -> Option<&'a crate::lp::row::Row> {
        if !self.dense.is_empty() {
            let slot = usize::try_from(id.get()).unwrap_or(usize::MAX);
            self.dense.get(slot).copied().flatten()
        } else {
            self.sparse.get(id).copied()
        }
    }

    pub(crate) fn record_of(&self, id: &row::Id) -> Option<cut::RowRef> {
        self.records.get(id).copied()
    }

    pub(crate) fn compatible_with(&self, row: &crate::lp::row::Row, boxes: &boxes::Boxes) -> bool {
        let joined = match self.lineage {
            Some(lineage) => boxes.validity().join_along(row.validity(), lineage),
            None => boxes.validity().join(row.validity()),
        };
        joined == Some(boxes.validity())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    mod cases {
        mod mutation {
            use crate::cut;
            use crate::cut::exact;
            use crate::cut::fixture;
            use crate::cut::gomory::{replay, tests};
            use crate::cut::mir::{self, gmi};
            use crate::model::column;

            // The checks catch a broken rounding: with an integer coefficient rounded to (a div δ)·keep +
            // (a mod δ) in place of (a div δ)·keep + max(0, a mod δ − r₀), the split no longer implies the
            // cut wherever that moves a coefficient, and the brute force finds points the broken cuts cut
            // off.
            #[test]
            fn a_broken_coefficient_is_caught() {
                let (mut moved, mut refused, mut cut_off) = (0, 0, 0);
                tests::prepared(
                    61,
                    400,
                    |mixed, attempt, candidate, multipliers, base, complements, gmi| {
                        let Ok((measured, _, _)) = gmi.round(base, 1) else {
                            return;
                        };
                        let delta = gmi.divisor();
                        let rounding = mir::Rounding::new(gmi.upper(), delta).unwrap();
                        let broken: Vec<(crate::cut::gomory::Var, i128, crate::cut::mir::Shift)> =
                            gmi.terms()
                                .iter()
                                .map(|(var, c, shift, integrality)| {
                                    let alpha = match integrality {
                                        column::Integrality::Integer => {
                                            c.div_euclid(delta) * rounding.keep()
                                                + c.rem_euclid(delta)
                                        }
                                        column::Integrality::Continuous => (*c).min(0),
                                    };
                                    (*var, alpha, *shift)
                                })
                                .filter(|(_, alpha, _)| *alpha != 0)
                                .collect();
                        let unchanged: Vec<(crate::cut::gomory::Var, i128)> = broken
                            .iter()
                            .map(|(var, alpha, _)| (*var, *alpha))
                            .collect();
                        if unchanged == measured {
                            return;
                        }
                        moved += 1;
                        let restored: Vec<(Vec<(crate::lp::column::Id, i128)>, i128)> = broken
                            .iter()
                            .map(|(var, alpha, shift)| {
                                let (value, constant) = shift.restore(*alpha).unwrap();
                                (gmi::Gmi::columns(base, *var, value).unwrap(), constant)
                            })
                            .collect();
                        let right = rounding.right().unwrap();
                        let upper = restored
                            .iter()
                            .fold(right, |upper, (_, constant)| upper - constant);
                        let row = exact::Derivation::new(
                            restored.into_iter().flat_map(|(terms, _)| terms),
                            upper,
                        )
                        .unwrap();
                        let trace =
                            attempt.trace(candidate, multipliers, base, complements, delta, &row);
                        let (rows, boxes) = attempt.inputs();
                        if !replay::Certificate::new(rows, boxes, attempt.map())
                            .holds(&trace, &unchanged, right, &row)
                        {
                            refused += 1;
                        }
                        if let Some(cut) = row.cut(cut::Family::Gomory, attempt.map(), boxes)
                            && fixture::Enumeration::new(mixed).cut(&cut).is_err()
                        {
                            cut_off += 1;
                        }
                    },
                );

                assert!(
                    moved > 300,
                    "{moved} moved {refused} refused {cut_off} cut off"
                );
                assert_eq!(refused, moved);
                assert!(cut_off > moved / 4, "{cut_off} of {moved} cut off a point");
            }

            // The checks catch a broken activity bound: with an integer activity measured from one step
            // inside its box, the derivation, its trace and its replay still agree with one another, but
            // the certificate's own reading of the row's box refuses the bound every time, and the brute
            // force finds points the cuts derived from it cut off.
            #[test]
            fn a_broken_activity_bound_is_caught() {
                let (mut broken, mut refused, mut cut_off) = (0, 0, 0);
                tests::prepared(
                    67,
                    400,
                    |mixed, attempt, candidate, multipliers, base, complements, _| {
                        let Some((var, shift)) = complements.iter().find(|(var, _)| match var {
                            crate::cut::gomory::Var::Activity(id) => {
                                base.activity(*id).is_some_and(|activity| {
                                    activity.integrality() == column::Integrality::Integer
                                })
                            }
                            crate::cut::gomory::Var::Column(_) => false,
                        }) else {
                            return;
                        };
                        let inside = match shift {
                            crate::cut::mir::Shift::Lower(lower) => {
                                crate::cut::mir::Shift::Lower(lower + 1)
                            }
                            crate::cut::mir::Shift::Upper(upper) => {
                                crate::cut::mir::Shift::Upper(upper - 1)
                            }
                        };
                        let mut moved = complements.clone();
                        moved.insert(*var, inside);
                        let Ok(gmi) = gmi::Gmi::new(base, &moved, candidate.var(), attempt.map())
                        else {
                            return;
                        };
                        let Ok((measured, right, row)) = gmi.round(base, 1) else {
                            return;
                        };
                        broken += 1;
                        let trace = attempt.trace(
                            candidate,
                            multipliers,
                            base,
                            &moved,
                            gmi.divisor(),
                            &row,
                        );
                        let (rows, boxes) = attempt.inputs();
                        if !replay::Certificate::new(rows, boxes, attempt.map())
                            .holds(&trace, &measured, right, &row)
                        {
                            refused += 1;
                        }
                        if let Some(cut) = row.cut(cut::Family::Gomory, attempt.map(), boxes)
                            && fixture::Enumeration::new(mixed).cut(&cut).is_err()
                        {
                            cut_off += 1;
                        }
                    },
                );

                assert!(
                    broken > 300,
                    "{broken} broken {refused} refused {cut_off} cut off"
                );
                assert_eq!(refused, broken);
                assert!(
                    cut_off > broken / 8,
                    "{cut_off} of {broken} cut off a point"
                );
            }
        }

        mod noisy {
            use std::collections::BTreeMap;

            use milp_simplex::row;

            use crate::cut::fixture;
            use crate::cut::gomory::tests::{self, program};
            use crate::cut::gomory::{self, attempt, pass, settings};
            use crate::testing::rng;

            // In place of each candidate's row of the basis inverse: random multipliers over every row, the
            // true row with its signs flipped at random, with entries scaled by powers of two, with entries
            // zeroed, and with one entry not finite. Any multipliers give a valid base, so every cut derived
            // from them holds at every point, and none of them panics.
            #[test]
            fn any_multipliers_give_only_valid_cuts() {
                let mut rng = rng::Rng::new(43, 0);
                let (mut cuts, mut skipped) = (0, BTreeMap::<gomory::Skip, u64>::new());
                for _ in 0..800 {
                    let mixed = program::program(&mut rng);
                    let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                        continue;
                    };
                    let settings = settings::Settings::default();
                    let (read, rows) = {
                        let (formulation, engine) = lp.parts();
                        let read =
                            pass::Reading::read(engine, formulation, &boxes, &point, &settings)
                                .unwrap();
                        let rows = read.rows(engine);
                        (read, rows)
                    };
                    let formulation = lp.formulation();
                    let ids: Vec<row::Id> = formulation.rows().iter().map(|row| row.id()).collect();
                    let lines = gomory::RowMap::from_rows(formulation.rows());
                    let enumeration = fixture::Enumeration::new(&mixed);

                    for kind in 0..5 {
                        let inverse: Vec<Option<Vec<(row::Id, f64)>>> = rows
                            .iter()
                            .map(|(_, entries)| {
                                let entries = entries.clone().unwrap_or_default();
                                Some(match kind {
                                    0 => {
                                        let mut drawn = Vec::new();
                                        for id in &ids {
                                            if rng.range(0, 2) > 0 {
                                                drawn.push((*id, rng.uniform(-1.0, 1.0)));
                                            }
                                        }
                                        drawn
                                    }
                                    1 => entries
                                        .iter()
                                        .map(|(id, value)| match rng.range(0, 1) {
                                            0 => (*id, -value),
                                            _ => (*id, *value),
                                        })
                                        .collect(),
                                    2 => entries
                                        .iter()
                                        .map(|(id, value)| {
                                            (
                                                *id,
                                                value * 2.0_f64.powi(rng.range(0, 40) as i32 - 20),
                                            )
                                        })
                                        .collect(),
                                    3 => entries
                                        .iter()
                                        .map(|(id, value)| match rng.range(0, 2) {
                                            0 => (*id, 0.0),
                                            _ => (*id, *value),
                                        })
                                        .collect(),
                                    _ => entries
                                        .iter()
                                        .enumerate()
                                        .map(|(at, (id, value))| match at {
                                            0 => (
                                                *id,
                                                *[f64::NAN, f64::INFINITY]
                                                    .get(rng.range(0, 1) as usize)
                                                    .unwrap(),
                                            ),
                                            _ => (*id, *value),
                                        })
                                        .collect(),
                                })
                            })
                            .collect();
                        let attempt = attempt::Attempt::new(
                            &lines,
                            &boxes,
                            formulation.map(),
                            &point,
                            &read,
                            &settings,
                        );
                        for (candidate, entries) in read.candidates().iter().zip(&inverse) {
                            match attempt.derive(candidate, entries.as_deref()).0 {
                                Ok(cut) => {
                                    cuts += 1;
                                    enumeration.cut(&cut).unwrap();
                                }
                                Err(skip) => *skipped.entry(skip).or_default() += 1,
                            }
                        }
                    }
                }

                assert!(cuts > 1_500, "{cuts} cuts {skipped:?}");
                assert!(
                    skipped
                        .get(&gomory::Skip::NonFinite)
                        .is_some_and(|count| *count > 100)
                );
            }
        }

        mod split {
            use crate::control::work;
            use crate::cut::gomory::tests::{self, program};
            use crate::cut::gomory::{self, pass, settings};
            use crate::testing::rng;

            // Each candidate's row of the basis inverse read through a view of its own, reopened for every
            // row, is bit for bit the row one view reads for all of them.
            #[test]
            fn a_reopened_view_reads_the_rows_one_view_reads() {
                let mut rng = rng::Rng::new(53, 0);
                let settings = settings::Settings::default();
                let (mut programs, mut rows) = (0, 0);
                for _ in 0..800 {
                    let mixed = program::program(&mut rng);
                    let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                        continue;
                    };
                    let (formulation, engine) = lp.parts();
                    let read = pass::Reading::read(engine, formulation, &boxes, &point, &settings)
                        .unwrap();
                    let once = read.rows(engine);
                    let mut out = Vec::new();
                    for (candidate, row) in &once {
                        let again = gomory::View::open(engine).unwrap().row(candidate, &mut out);
                        let bits = |row: &Option<Vec<(milp_simplex::row::Id, f64)>>| {
                            row.as_ref().map(|entries| {
                                entries
                                    .iter()
                                    .map(|(id, value)| (*id, value.to_bits()))
                                    .collect::<Vec<_>>()
                            })
                        };
                        assert_eq!(bits(&again), bits(row), "{mixed:?}");
                        rows += usize::from(row.is_some());
                    }
                    programs += 1;
                }

                assert!(
                    programs > 400 && rows > 1_000,
                    "{programs} programs, {rows} rows"
                );
            }

            // A pass split into steps of one candidate each finds the cuts the pass in one step finds, in
            // the same order, with the same engine work charged but for each step's rounding up to a whole
            // unit; what the steps read is what the one step read and the header once more for every step
            // past the first.
            #[test]
            fn a_pass_in_steps_finds_what_one_step_finds() {
                let mut rng = rng::Rng::new(59, 0);
                let settings = settings::Settings::default();
                let weights = work::Weights::default();
                let (mut compared, mut split) = (0, 0);
                for _ in 0..800 {
                    let mixed = program::program(&mut rng);
                    let (Some((mut whole, boxes, point)), Some((mut stepped, _, _))) =
                        (tests::solved(&mixed), tests::solved(&mixed))
                    else {
                        continue;
                    };
                    let gomory = gomory::Gomory::new(&boxes, &point, settings, weights);
                    let one = gomory.separate(&mut whole);
                    let header = u64::from(stepped.engine().model().rows());

                    let mut pass = None;
                    let (mut steps, mut touched, mut charged) = (0, 0, work::Units::new(0));
                    let last = loop {
                        let step = gomory.step(&mut stepped, &mut pass, work::Units::new(1));
                        steps += 1;
                        let separated = match step {
                            gomory::Stepped::Going(separated) => {
                                assert!(separated.clone().into_cuts().is_empty(), "{mixed:?}");
                                separated
                            }
                            gomory::Stepped::Done(separated) => break separated,
                        };
                        touched += separated.touched();
                        charged = charged.add(separated.charged());
                        assert!(steps < 1_000, "{mixed:?}");
                    };
                    touched += last.touched();
                    charged = charged.add(last.charged());

                    assert_eq!(
                        last.clone().into_cuts(),
                        one.clone().into_cuts(),
                        "{mixed:?}"
                    );
                    assert!(charged >= one.charged(), "{mixed:?}");
                    assert!(
                        charged.get() <= one.charged().get() + steps,
                        "{steps} steps: {mixed:?}"
                    );
                    assert_eq!(
                        touched,
                        one.touched() + (steps - 1) * header,
                        "{steps} steps: {mixed:?}"
                    );
                    split += usize::from(steps > 1);
                    compared += 1;
                }

                assert!(
                    compared > 400 && split > 200,
                    "{compared} compared, {split} split"
                );
            }
        }

        mod stated {
            use std::collections::BTreeMap;

            use proptest::prelude::*;

            use milp_simplex::bound;

            use crate::certificate;
            use crate::certificate::derivation;
            use crate::cut::fixture;
            use crate::cut::gomory::tests::{self, program};
            use crate::cut::gomory::{self, replay, settings};
            use crate::cut::{pool, stating};
            use crate::lp::{boxes, formulation};
            use crate::model::{column, ratio};
            use crate::testing::rng;

            // Under each arm, the weighted sum of its premises in the at-most form, checked exactly in
            // integers over the problem's columns: its terms are the split row's times the arm's scale and
            // its right side at most the row's; every column bound it weighs is the box's side, and every
            // row side the row's own, over its divisor and rounded inward. None where a premise misses.
            fn arm_holds(
                split: &derivation::Split,
                place: usize,
                (formulation, boxes): (&formulation::Formulation, &boxes::Boxes),
            ) -> Option<bool> {
                let arm = split.arms().get(place)?;
                let (disjunction, beta) = (split.disjunction().terms(), split.disjunction().rhs());
                let mut terms: BTreeMap<column::Id, i128> = BTreeMap::new();
                let mut rhs: i128 = 0;
                let mut add =
                    |listed: &[(column::Id, i128)], right: i128, weight: i128| -> Option<()> {
                        for (column, value) in listed {
                            let entry = terms.entry(*column).or_insert(0);
                            *entry = entry.checked_add(value.checked_mul(weight)?)?;
                        }
                        rhs = rhs.checked_add(right.checked_mul(weight)?)?;
                        Some(())
                    };
                for (premise, weight) in arm.weights() {
                    if *weight < 0 {
                        return Some(false);
                    }
                    match premise {
                        derivation::Premised::Assumed => match place {
                            0 => add(disjunction, beta, *weight)?,
                            _ => {
                                let negated: Vec<(column::Id, i128)> = disjunction
                                    .iter()
                                    .map(|(id, value)| (*id, -value))
                                    .collect();
                                add(&negated, -beta - 1, *weight)?;
                            }
                        },
                        derivation::Premised::Column {
                            column,
                            side,
                            value,
                        } => {
                            let range = boxes.problem_column(*column)?;
                            let (coefficient, held) = match side {
                                bound::Side::Lower => (-1, range.lower() >= *value),
                                bound::Side::Upper => (1, range.upper() <= *value),
                            };
                            if !held {
                                return Some(false);
                            }
                            add(
                                &[(*column, coefficient)],
                                coefficient * i128::from(*value),
                                *weight,
                            )?;
                        }
                        derivation::Premised::Row {
                            row,
                            side,
                            divisor,
                            value,
                        } => {
                            let certificate::Named::Problem(id) = row else {
                                return Some(false);
                            };
                            let stated = formulation.problem().rows().get(*id)?;
                            let range = boxes.problem_row(*id)?;
                            let divisor = i128::from(*divisor);
                            let sign: i128 = match side {
                                bound::Side::Lower => -1,
                                bound::Side::Upper => 1,
                            };
                            let over: Vec<(column::Id, i128)> = stated
                                .terms()
                                .iter()
                                .map(|(column, value)| {
                                    let value = i128::from(*value);
                                    (value % divisor == 0)
                                        .then_some((*column, sign * value / divisor))
                                })
                                .collect::<Option<_>>()?;
                            let held = match side {
                                bound::Side::Lower => {
                                    i128::from(*value)
                                        <= -(-i128::from(range.lower())).div_euclid(divisor)
                                }
                                bound::Side::Upper => {
                                    i128::from(*value)
                                        >= i128::from(range.upper()).div_euclid(divisor)
                                }
                            };
                            if !held {
                                return Some(false);
                            }
                            add(&over, sign * i128::from(*value), *weight)?;
                        }
                    }
                }
                let (row, upper) = (split.row().terms(), split.row().rhs());
                let scale = arm.scale();
                let wanted: BTreeMap<column::Id, i128> = row
                    .iter()
                    .map(|(id, value)| (*id, value * scale))
                    .filter(|(_, value)| *value != 0)
                    .collect();
                terms.retain(|_, value| *value != 0);

                Some(terms == wanted && rhs <= upper.checked_mul(scale)?)
            }

            // Every tableau cut of random programs states its split for a proof writer: integral over
            // integer columns alone, and under each arm its premises sum to the row exactly.
            #[test]
            fn every_gomory_cut_states_a_split_its_arms_reach() {
                let mut rng = rng::Rng::new(47, 0);
                let (mut cuts, mut stated) = (0, 0);
                for _ in 0..1_500 {
                    let mixed = program::program(&mut rng);
                    let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                        continue;
                    };
                    for cut in
                        tests::separate(&mut lp, &boxes, &point, settings::Settings::default())
                    {
                        cuts += 1;
                        let pool::Proof::Mir(trace) = cut.proof() else {
                            panic!("a tableau cut carries its trace: {cut:?}");
                        };
                        let formulation = lp.formulation();
                        let split = trace
                            .stated(formulation)
                            .unwrap_or_else(|| panic!("a tableau cut states its split: {mixed:?}"));
                        let disjunction = split.disjunction().terms();
                        assert!(
                            disjunction.iter().all(|(column, _)| formulation
                                .map()
                                .column(*column)
                                .and_then(|id| formulation.map().integrality(id))
                                == Some(column::Integrality::Integer)),
                            "the split is over integer columns alone: {mixed:?}"
                        );
                        for place in 0..2 {
                            assert_eq!(
                                arm_holds(&split, place, (formulation, &boxes)),
                                Some(true),
                                "arm {place} reaches the row: {mixed:?}"
                            );
                        }
                        let written: Vec<(column::Id, i128)> = cut
                            .terms()
                            .iter()
                            .map(|(id, value)| (id.problem(), i128::from(*value)))
                            .collect();
                        let row = split.row().terms();
                        let divisor = row
                            .first()
                            .zip(written.first())
                            .map(|((_, a), (_, b))| a / b);
                        assert!(
                            divisor.is_some_and(|divisor| divisor > 0
                                && row.len() == written.len()
                                && row
                                    .iter()
                                    .zip(&written)
                                    .all(|((x, a), (y, b))| x == y && *a == divisor * b)),
                            "the entered cut is the split row over its divisor: {mixed:?}"
                        );
                        stated += 1;
                    }
                }

                assert!(cuts > 1_000 && stated == cuts, "{stated} of {cuts} stated");
            }

            #[test]
            fn larger_k_multiplier_and_replayed_cuts_state_valid_splits() {
                let mixed = crate::cut::fixture::Mixed::costed(
                    vec![
                        (0, 1, column::Integrality::Integer),
                        (0, 6, column::Integrality::Integer),
                    ],
                    vec![(vec![6, 1], milp_simplex::row::Range::AtLeast(1))],
                    vec![1, 10],
                );
                let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                    panic!("expected optimal LP");
                };
                let settings = crate::cut::gomory::settings::Settings {
                    away_rhs: crate::model::ratio::Ratio::new(1, 5).unwrap(),
                    commit: crate::cut::gomory::settings::Commit::Replayed,
                    ..crate::cut::gomory::settings::Settings::default()
                };
                let cuts = tests::separate(&mut lp, &boxes, &point, settings);
                assert!(
                    !cuts.is_empty(),
                    "expected k > 1 fallback to separate when f0 = 1/6 < away_rhs = 1/5"
                );
                let enumeration = crate::cut::fixture::Enumeration::new(&mixed);
                let formulation = lp.formulation();
                for cut in &cuts {
                    enumeration.cut(cut).unwrap();
                    let pool::Proof::Mir(trace) = cut.proof() else {
                        panic!("expected Mir proof: {cut:?}");
                    };
                    let split = trace.stated(formulation).expect("split must state");
                    assert_eq!(arm_holds(&split, 0, (formulation, &boxes)), Some(true));
                    assert_eq!(arm_holds(&split, 1, (formulation, &boxes)), Some(true));
                }
            }

            #[test]
            fn relaxed_trace_stated_deduplicates_repeated_column_premises() {
                let mixed = crate::cut::fixture::Mixed::costed(
                    vec![
                        (0, 10, column::Integrality::Continuous),
                        (0, 1, column::Integrality::Integer),
                    ],
                    vec![(vec![-3, 6], milp_simplex::row::Range::AtLeast(1))],
                    vec![1, 1],
                );
                let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                    panic!("expected optimal LP");
                };
                let settings = crate::cut::gomory::settings::Settings {
                    away_rhs: crate::model::ratio::Ratio::new(1, 5).unwrap(),
                    commit: crate::cut::gomory::settings::Commit::Replayed,
                    ..crate::cut::gomory::settings::Settings::default()
                };
                let cuts = tests::separate(&mut lp, &boxes, &point, settings);
                let formulation = lp.formulation();
                for cut in &cuts {
                    if let pool::Proof::Mir(trace) = cut.proof()
                        && let Some(split) = trace.stated(formulation)
                    {
                        for arm in split.arms() {
                            let weights = arm.weights();
                            for i in 0..weights.len() {
                                for j in (i + 1)..weights.len() {
                                    assert_ne!(
                                        weights.get(i).map(|w| w.0),
                                        weights.get(j).map(|w| w.0),
                                        "duplicate premise in split arm: {weights:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }

            proptest! {
                #![proptest_config(ProptestConfig::with_cases(128))]

                #[test]
                fn proptest_gomory_multi_k_and_relaxed_trace_replay_and_state_valid_splits(
                    seed in 0_u64..10_000,
                    away_num in 1_u32..4,
                ) {
                    let mut rng = rng::Rng::new(seed, 0x6041);
                    let mixed = program::program(&mut rng);
                    let Some((mut lp, boxes, point)) = tests::solved(&mixed) else {
                        return Ok(());
                    };
                    let enumeration = fixture::Enumeration::new(&mixed);
                    let settings = settings::Settings {
                        away_rhs: ratio::Ratio::new(away_num, 10).unwrap(),
                        commit: settings::Commit::Replayed,
                        ..settings::Settings::default()
                    };
                    let cuts = tests::separate(&mut lp, &boxes, &point, settings);
                    let formulation = lp.formulation();
                    let row_map = gomory::RowMap::from_formulation(formulation, BTreeMap::new());
                    let replay = replay::Replay::new(&row_map, &boxes, formulation.map());
                    let adapter = stating::Stating::new(&lp);

                    for cut in &cuts {
                        prop_assert!(
                            enumeration.cut(cut).is_ok(),
                            "invalid Gomory cut {:?} for seed {}",
                            cut,
                            seed
                        );
                        let pool::Proof::Mir(trace) = cut.proof() else {
                            prop_assert!(false, "expected Mir trace on cut {:?}", cut);
                            continue;
                        };
                        let Some(replayed) = replay.cut(trace) else {
                            prop_assert!(false, "Commit::Replayed trace failed replay on seed {}", seed);
                            continue;
                        };
                        let Some(replayed_cut) = replayed.cut else {
                            prop_assert!(false, "Commit::Replayed cut reconstruction failed on seed {}", seed);
                            continue;
                        };
                        prop_assert_eq!(replayed_cut.terms(), cut.terms());
                        prop_assert_eq!(replayed_cut.upper(), cut.upper());

                        let Some(split) = trace.stated(formulation) else {
                            prop_assert!(false, "trace.stated failed on seed {}", seed);
                            continue;
                        };
                        prop_assert!(adapter.cut(cut).is_some(), "Stating::cut failed on seed {}", seed);
                        let all_integer = split.disjunction().terms().iter().all(|(col, _)| {
                            formulation
                                .map()
                                .column(*col)
                                .and_then(|id| formulation.map().integrality(id))
                                == Some(column::Integrality::Integer)
                        });
                        prop_assert!(all_integer);
                        for place in 0..2 {
                            prop_assert_eq!(
                                arm_holds(&split, place, (formulation, &boxes)),
                                Some(true),
                                "arm {} failed on seed {}",
                                place,
                                seed
                            );
                        }
                        for arm in split.arms() {
                            let weights = arm.weights();
                            for i in 0..weights.len() {
                                for j in (i + 1)..weights.len() {
                                    prop_assert_ne!(
                                        weights.get(i).map(|w| w.0),
                                        weights.get(j).map(|w| w.0),
                                        "duplicate premise in split arm on seed {}",
                                        seed
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    use std::collections::BTreeMap;

    use milp_simplex::{outcome, solve};

    use crate::control::work;
    use crate::cut::gomory::{self, attempt, base, multipliers, pass, settings};
    use crate::cut::mir::{self, gmi};
    use crate::cut::{self, fixture};
    use crate::lp::{self, boxes, vertex};
    use crate::testing::rng;

    // The program's node LP solved to its optimum, its boxes and the vertex; none when the LP has
    // no optimum.
    pub(crate) fn solved(
        mixed: &fixture::Mixed,
    ) -> Option<(lp::NodeLp, boxes::Boxes, vertex::Vertex)> {
        let mut lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let values: Vec<f64> = match lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(10_000),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            })
            .unwrap()
        {
            outcome::Outcome::Optimal(view) => view.values().map(|(_, value)| value).collect(),
            _ => return None,
        };

        Some((lp, boxes, vertex::Vertex::new(values)))
    }

    pub(crate) fn separate(
        lp: &mut lp::NodeLp,
        boxes: &boxes::Boxes,
        point: &vertex::Vertex,
        settings: settings::Settings,
    ) -> Vec<cut::Cut> {
        gomory::Gomory::new(boxes, point, settings, work::Weights::default())
            .separate(lp)
            .into_cuts()
    }

    // For every candidate of `programs` random programs whose base comes to be measured with its
    // divisor: the program, the attempt and what it prepared.
    pub(crate) fn prepared(
        seed: u64,
        programs: usize,
        mut each: impl FnMut(
            &fixture::Mixed,
            &attempt::Attempt<'_>,
            &multipliers::Candidate,
            &multipliers::Multipliers,
            &base::ActivityBase,
            &BTreeMap<gomory::Var, mir::Shift>,
            &gmi::Gmi,
        ),
    ) {
        let mut rng = rng::Rng::new(seed, 0);
        let settings = settings::Settings::default();
        for _ in 0..programs {
            let mixed = program::program(&mut rng);
            let Some((mut lp, boxes, point)) = solved(&mixed) else {
                continue;
            };
            let (read, inverse) = {
                let (formulation, engine) = lp.parts();
                let read =
                    pass::Reading::read(engine, formulation, &boxes, &point, &settings).unwrap();
                let inverse = read.rows(engine);
                (read, inverse)
            };
            let formulation = lp.formulation();
            let rows = gomory::RowMap::from_rows(formulation.rows());
            let attempt =
                attempt::Attempt::new(&rows, &boxes, formulation.map(), &point, &read, &settings);
            for (candidate, inverse) in &inverse {
                if let Ok(prepared) = attempt.prepare(candidate, inverse.as_deref()) {
                    each(
                        &mixed,
                        &attempt,
                        candidate,
                        &prepared.multipliers,
                        &prepared.base,
                        &prepared.complements,
                        &prepared.gmi,
                    );
                }
            }
        }
    }

    // Every cut a pass derives at the LP optimum of a random program holds at every point of it,
    // checked exactly; each cut was also replayed from its trace and its split checked on the way.
    #[test]
    fn every_gomory_cut_holds_at_every_point() {
        let mut rng = rng::Rng::new(41, 0);
        let (mut programs, mut cuts, mut violated) = (0, 0, 0);
        for _ in 0..3_000 {
            let mixed = program::program(&mut rng);
            let Some((mut lp, boxes, point)) = solved(&mixed) else {
                continue;
            };
            programs += 1;
            let enumeration = fixture::Enumeration::new(&mixed);
            for cut in separate(&mut lp, &boxes, &point, settings::Settings::default()) {
                cuts += 1;
                if cut.efficacy(&point) > 1e-6 {
                    violated += 1;
                }
                enumeration.cut(&cut).unwrap();
            }
        }

        assert!(programs > 1_500, "{programs} programs solved");
        assert!(
            cuts > 2_500 && violated == cuts,
            "{cuts} cuts, {violated} violated"
        );
    }

    pub(crate) mod program {
        use milp_simplex::row;

        use crate::cut::fixture;
        use crate::model::column;
        use crate::testing::rng;

        // A tiny mixed program of the shapes a caller's models are built from, with a random objective
        // so its LP optimum is often fractional: covering rows over binaries, links x ≤ q·y, a price
        // ceiling, a share row of percentage coefficients over a continuous total, and at random a
        // budget, a packing row, a ratio over continuous columns, a big-M row and a dense row of large
        // coprime coefficients.
        pub(crate) fn program(rng: &mut rng::Rng) -> fixture::Mixed {
            let integers = rng.range(3, 5) as usize;
            let mut columns: Vec<(i64, i64, column::Integrality)> = (0..integers)
                .map(|_| {
                    let (lower, upper) = *[(0, 1), (0, 1), (0, 2), (0, 3), (-1, 2)]
                        .get(rng.range(0, 4) as usize)
                        .unwrap();
                    (lower, upper, column::Integrality::Integer)
                })
                .collect();
            let continuous = rng.range(0, 2) as usize;
            columns.extend((0..continuous).map(|_| {
                let upper = *[1, 5, 50].get(rng.range(0, 2) as usize).unwrap();
                (0, upper, column::Integrality::Continuous)
            }));
            let count = columns.len();
            let pick = |rng: &mut rng::Rng| rng.range(0, integers as u64 - 1) as usize;

            let mut rows: Vec<(Vec<i64>, row::Range)> = Vec::new();
            for _ in 0..rng.range(1, 2) {
                let mut terms = vec![0_i64; count];
                for _ in 0..rng.range(2, 3) {
                    *terms.get_mut(pick(rng)).unwrap() = 1 + rng.range(0, 2) as i64;
                }
                let demand = 1 + rng.range(0, 2) as i64;
                rows.push((terms, row::Range::AtLeast(demand)));
            }
            if integers >= 2 {
                let (x, y) = (pick(rng), pick(rng));
                if x != y {
                    let mut terms = vec![0_i64; count];
                    *terms.get_mut(x).unwrap() = 1;
                    *terms.get_mut(y).unwrap() = -(1 + rng.range(0, 3) as i64);
                    rows.push((terms, row::Range::AtMost(0)));
                }
            }
            let prices: Vec<i64> = (0..count).map(|_| 1 + rng.range(0, 19) as i64).collect();
            let ceiling: i64 = prices.iter().sum::<i64>() / 2 + rng.range(0, 10) as i64;
            rows.push((prices.clone(), row::Range::AtMost(ceiling)));
            if continuous > 0 {
                let total = count - 1;
                let share = 10 + rng.range(0, 80) as i64;
                let mut terms: Vec<i64> = prices.iter().map(|price| price * 100).collect();
                *terms.get_mut(total).unwrap() = -share;
                let pull = rng.range(0, 1) as i64;
                let range = match pull {
                    0 => row::Range::AtLeast(0),
                    _ => row::Range::AtMost(0),
                };
                rows.push((terms, range));
            }
            for _ in 0..rng.range(0, 3) {
                let mut terms = vec![0_i64; count];
                let range = match rng.range(0, 4) {
                    0 => {
                        for value in terms.iter_mut().take(integers) {
                            *value = rng.range(0, 9) as i64;
                        }
                        row::Range::AtMost(rng.range(3, 15) as i64)
                    }
                    1 => {
                        for _ in 0..3 {
                            *terms.get_mut(pick(rng)).unwrap() = 1;
                        }
                        row::Range::AtMost(1)
                    }
                    2 if continuous == 2 => {
                        *terms.get_mut(count - 2).unwrap() = 1;
                        *terms.get_mut(count - 1).unwrap() = -(1 + rng.range(0, 3) as i64);
                        row::Range::AtMost(0)
                    }
                    3 if continuous > 0 => {
                        *terms.get_mut(count - 1).unwrap() = 1;
                        *terms.get_mut(pick(rng)).unwrap() = -50;
                        row::Range::AtMost(0)
                    }
                    _ => {
                        for (value, prime) in terms.iter_mut().zip([97, 89, 83, 79, 73, 71]) {
                            *value = prime * (rng.range(0, 2) as i64 - 1);
                        }
                        let right = rng.range(0, 200) as i64 - 50;
                        match rng.range(0, 1) {
                            0 => row::Range::AtMost(right),
                            _ => row::Range::between(right - 60, right).unwrap(),
                        }
                    }
                };
                rows.push((terms, range));
            }
            let draft = fixture::Mixed::new(columns.clone(), Vec::new());
            let rows: Vec<(Vec<i64>, row::Range)> = rows
                .into_iter()
                .filter(|(terms, range)| {
                    terms.iter().any(|value| *value != 0) && draft.reaches(terms, *range)
                })
                .collect();
            let costs: Vec<i64> = (0..count).map(|_| rng.range(0, 10) as i64 - 5).collect();

            fixture::Mixed::costed(columns, rows, costs)
        }
    }

    mod closed {
        use std::collections::BTreeMap;

        use milp_simplex::row;

        use crate::cut;
        use crate::cut::exact;
        use crate::cut::fixture;
        use crate::cut::gomory::{self, base, pass, tests};
        use crate::cut::mir::{self, gmi};
        use crate::lp::vertex;
        use crate::model::column;

        // In the measured variables the rounding at δ with remainder r₀ = b mod δ, keep = δ − r₀, is
        // the textbook cut Σ γ·v ≥ 1 up to the base: keep·c − δ·α equals keep·r₀ times γ, with γ =
        // min(r/r₀, (δ − r)/(δ − r₀)) for an integer variable of remainder r, c/r₀ for a continuous one of
        // coefficient c ≥ 0 and −c/(δ − r₀) for c < 0, and keep·b − δ·β = keep·r₀.
        #[test]
        fn the_rounding_is_the_textbook_cut_in_the_measured_variables() {
            let mut checked = 0;
            tests::prepared(53, 1_000, |_, _, _, _, base, _, gmi| {
                let Ok((measured, right, _)) = gmi.round(base, 1) else {
                    return;
                };
                let cut: BTreeMap<gomory::Var, i128> = measured.into_iter().collect();
                let delta = gmi.divisor();
                let remainder = gmi.upper().rem_euclid(delta);
                let keep = delta - remainder;
                for (var, c, _, integrality) in gmi.terms() {
                    let alpha = cut.get(var).copied().unwrap_or(0);
                    let left = keep * c - delta * alpha;
                    let expected = match integrality {
                        column::Integrality::Integer => {
                            let r = c.rem_euclid(delta);
                            (r * keep).min((delta - r) * remainder)
                        }
                        column::Integrality::Continuous if *c >= 0 => c * keep,
                        column::Integrality::Continuous => -c * remainder,
                    };
                    assert_eq!(left, expected, "{var:?}");
                }
                assert_eq!(keep * gmi.upper() - delta * right, keep * remainder);
                checked += 1;
            });

            assert!(checked > 800, "{checked} bases");
        }

        // On an equation with the divisor forced, the row and its negation give the same cut once
        // written back over the columns, where the equation itself vanishes.
        #[test]
        fn the_row_and_its_negation_give_the_same_cut() {
            let mut compared = 0;
            tests::prepared(59, 1_000, |_, attempt, _, _, base, _, gmi| {
                let Ok((_, _, row)) = gmi.round(base, 1) else {
                    return;
                };
                let delta = gmi.divisor();
                let negated = mir::Rounding::new(-gmi.upper(), delta).unwrap();
                let restored: Vec<(Vec<(crate::lp::column::Id, i128)>, i128)> = gmi
                    .terms()
                    .iter()
                    .filter_map(|(var, c, shift, integrality)| {
                        let alpha = match integrality {
                            column::Integrality::Integer => negated.coefficient(-c).unwrap(),
                            column::Integrality::Continuous => (-c).min(0),
                        };
                        let (value, constant) = shift.restore(alpha).unwrap();
                        (alpha != 0)
                            .then(|| (gmi::Gmi::columns(base, *var, value).unwrap(), constant))
                    })
                    .collect();
                let right = restored
                    .iter()
                    .fold(negated.right().unwrap(), |right, (_, constant)| {
                        right - constant
                    });
                let other = exact::Derivation::new(
                    restored.into_iter().flat_map(|(terms, _)| terms),
                    right,
                )
                .unwrap();
                let map = attempt.map();
                let (_, boxes) = attempt.inputs();
                assert_eq!(
                    row.cut(cut::Family::Gomory, map, boxes),
                    other.cut(cut::Family::Gomory, map, boxes)
                );
                compared += 1;
            });

            assert!(compared > 800, "{compared} compared");
        }

        // A program of two integer columns in [0, 2] and a continuous one in [0, 1] with three rows:
        // 2x + 4y in [−3, 5], 2x + 2y = 3 and 2x + 4y + z ≤ 5.
        fn gcds() -> fixture::Mixed {
            let integer = |upper| (0, upper, column::Integrality::Integer);
            fixture::Mixed::new(
                vec![
                    integer(2),
                    integer(2),
                    (0, 1, column::Integrality::Continuous),
                ],
                vec![
                    (vec![2, 4, 0], row::Range::between(-3, 5).unwrap()),
                    (vec![2, 2, 0], row::Range::Equal(3)),
                    (vec![2, 4, 1], row::Range::AtMost(5)),
                ],
            )
        }

        // A row of integer columns with gcd 2 is the integer z = s/2 boxed by its range halved and
        // rounded inward; one whose halved box holds no integer is refused; a row with a continuous
        // column stays the continuous activity in its own box.
        #[test]
        fn an_integer_row_is_its_activity_over_its_gcd() {
            let mixed = gcds();
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let rows = lp.formulation().rows();
            let of = |at: usize| {
                let row = rows.get(at).unwrap();
                base::Activity::new(
                    row.terms(),
                    boxes.row(row.id()).unwrap(),
                    lp.formulation().map(),
                )
            };

            let halved = of(0).unwrap();
            assert_eq!(halved.integrality(), column::Integrality::Integer);
            assert_eq!(
                (halved.divisor(), halved.lower(), halved.upper()),
                (2, 0, 2)
            );
            assert_eq!(of(1), Err(gomory::Skip::EmptyBox));
            let mixed_row = of(2).unwrap();
            assert_eq!(mixed_row.integrality(), column::Integrality::Continuous);
            assert_eq!(
                (mixed_row.divisor(), mixed_row.lower(), mixed_row.upper()),
                (1, 0, 5)
            );
        }

        // Bounds at or past the limit are not measured from: a column with only such bounds refuses
        // the base, and one with a single usable bound is measured from it wherever the point is. A
        // logical at the side its row's multiplier disagrees with is measured from that side. A
        // candidate the base does not hold has no divisor.
        #[test]
        fn every_variable_is_measured_from_a_usable_bound_of_the_boxes() {
            let program = |lower| {
                fixture::Mixed::new(
                    vec![
                        (0, 1, column::Integrality::Integer),
                        (0, 1, column::Integrality::Integer),
                        (lower, 100, column::Integrality::Continuous),
                    ],
                    vec![
                        (vec![1, 1, 0], row::Range::AtMost(1)),
                        (vec![2, 1, 1], row::Range::AtLeast(1)),
                    ],
                )
            };
            for (lower, expected) in [(-100, None), (0, Some(crate::cut::mir::Shift::Lower(0)))] {
                let mixed = program(lower);
                let lp = mixed.lp();
                let boxes = fixture::Mixed::boxes(&lp);
                let formulation = lp.formulation();
                let rows = gomory::RowMap::from_rows(formulation.rows());
                let ids: Vec<row::Id> = formulation.rows().iter().map(|row| row.id()).collect();
                let (first, second) = (*ids.first().unwrap(), *ids.get(1).unwrap());
                let base = base::ActivityBase::new(
                    &[(first, -1), (second, 2)],
                    &rows,
                    &boxes,
                    formulation.map(),
                )
                .unwrap();
                let sittings = pass::Sittings::new(
                    vec![gomory::Sitting::Basic; 3],
                    [(first, gomory::Sitting::Upper(1))].into_iter().collect(),
                );
                let point = vertex::Vertex::new(vec![0.5, 0.5, 90.0]);
                let measured =
                    base::Measure::new(&boxes, &rows, &sittings, &point, 32).complements(&base);
                let column = gomory::Var::Column(formulation.map().columns().nth(2).unwrap().0);
                match expected {
                    None => assert_eq!(measured, Err(gomory::Skip::Unbounded)),
                    Some(shift) => {
                        let measured = measured.unwrap();
                        assert_eq!(measured.get(&column), Some(&shift));
                        assert_eq!(
                            measured.get(&gomory::Var::Activity(first)),
                            Some(&crate::cut::mir::Shift::Upper(1))
                        );
                        let present =
                            gomory::Var::Column(formulation.map().columns().nth(1).unwrap().0);
                        let without = base::ActivityBase::new(
                            &[(second, 2)],
                            &rows,
                            &boxes,
                            formulation.map(),
                        )
                        .unwrap();
                        let complements = base::Measure::new(&boxes, &rows, &sittings, &point, 32)
                            .complements(&without)
                            .unwrap();
                        let held =
                            gmi::Gmi::new(&without, &complements, present, formulation.map());
                        assert!(held.is_ok());
                        let missing = gomory::Var::Activity(first);
                        assert_eq!(
                            gmi::Gmi::new(&without, &complements, missing, formulation.map()),
                            Err(gomory::Skip::DivisorZero)
                        );
                    }
                }
            }
        }
    }

    mod path {
        use milp_simplex::{outcome, solve};

        use crate::control::work;
        use crate::cut;
        use crate::cut::gomory::tests::{self, program};
        use crate::cut::gomory::{self, settings};
        use crate::lp;
        use crate::testing::rng;

        // The cut appended and the LP solved again: the pivots that took and the point it reached.
        fn resolve(lp: &mut lp::NodeLp, cut: &cut::Cut) -> (u64, Option<Vec<f64>>) {
            let every = lp.formulation().problem().validity();
            lp.append(cut.terms(), cut.upper(), every, None).unwrap();
            let before = lp.engine().counters().pivots;
            let values = match lp
                .engine_mut()
                .solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(10_000),
                    },
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap()
            {
                outcome::Outcome::Optimal(view) => {
                    Some(view.values().map(|(_, value)| value).collect())
                }
                _ => None,
            };

            (lp.engine().counters().pivots - before, values)
        }

        // Reading the tableau changes nothing a later solve looks at: two copies of a program solved
        // alike, one of them read by a pass, then both given the same cut and solved again, take the
        // same pivots to the same point. At an integral optimum a pass finds no candidate, derives
        // nothing and charges nothing.
        #[test]
        fn reading_the_tableau_leaves_the_lp_path_as_it_was() {
            let mut rng = rng::Rng::new(47, 0);
            let (mut compared, mut integral) = (0, 0);
            for _ in 0..800 {
                let mixed = program::program(&mut rng);
                let (Some((mut read, boxes, point)), Some((mut left, _, _))) =
                    (tests::solved(&mixed), tests::solved(&mixed))
                else {
                    continue;
                };
                let separated = gomory::Gomory::new(
                    &boxes,
                    &point,
                    settings::Settings::default(),
                    work::Weights::default(),
                )
                .separate(&mut read);
                if point.integral(read.formulation().map()) {
                    integral += 1;
                    assert_eq!(separated.charged().get(), 0);
                    assert!(separated.clone().into_cuts().is_empty());
                }
                let Some(cut) = separated.into_cuts().into_iter().next() else {
                    continue;
                };
                assert_eq!(resolve(&mut read, &cut), resolve(&mut left, &cut));
                compared += 1;
            }

            assert!(
                compared > 200 && integral > 20,
                "{compared} compared, {integral} integral"
            );
        }

        #[test]
        fn row_map_handles_dense_gaps_and_sparse_fallback() {
            let mixed = crate::cut::fixture::Mixed::new(
                vec![(0, 10, crate::model::column::Integrality::Continuous)],
                vec![(vec![1], milp_simplex::row::Range::AtLeast(1)); 80],
            );
            let lp = mixed.lp();
            let all_rows = lp.formulation().rows();
            let first = all_rows.first().unwrap();
            let at = |idx: usize| all_rows.get(idx).unwrap();
            let dense_rows = vec![first.clone(), at(3).clone(), at(10).clone()];
            let dense = crate::cut::gomory::RowMap::from_rows(&dense_rows);
            assert_eq!(dense.get(&first.id()).map(|r| r.id()), Some(first.id()));
            assert_eq!(dense.get(&at(3).id()).map(|r| r.id()), Some(at(3).id()));
            assert_eq!(dense.get(&at(10).id()).map(|r| r.id()), Some(at(10).id()));
            assert!(dense.get(&at(1).id()).is_none());
            assert!(dense.get(&at(79).id()).is_none());

            let sparse_rows = vec![at(1).clone(), at(79).clone()];
            let sparse = crate::cut::gomory::RowMap::from_rows(&sparse_rows);
            assert_eq!(sparse.get(&at(1).id()).map(|r| r.id()), Some(at(1).id()));
            assert_eq!(sparse.get(&at(79).id()).map(|r| r.id()), Some(at(79).id()));
            assert!(sparse.get(&at(40).id()).is_none());

            let empty = crate::cut::gomory::RowMap::from_rows(&[]);
            assert!(empty.get(&first.id()).is_none());
            assert!(empty.get(&at(79).id()).is_none());
        }
    }
}
