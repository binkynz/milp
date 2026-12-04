//! First-UIP conflict analysis with bound widening.
//!
//! # References
//!
//! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

mod explain {
    //! Exact linear-row conflict explanation and bound widening.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeMap;

    use milp_core::lp::analysis;
    use milp_core::lp::{column, propagation};
    use milp_core::model::column as core_column;
    use milp_simplex::bound;

    use crate::conflict::clause::literal;
    use crate::conflict::resolve::trail;

    impl<'a> super::Resolver<'a> {
        pub(super) fn explain_line_contradiction(
            &self,
            row_line: &analysis::Line<'_>,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            touched: &mut u64,
        ) -> Option<Vec<literal::Literal>> {
            let open = row_line.steering();
            if !open.upper
                && let Some(premises) = self.explain_inequality(
                    row_line.terms(),
                    1,
                    i128::from(row_line.upper()),
                    None,
                    boxes,
                    touched,
                )
            {
                return Some(premises);
            }
            if !open.lower
                && let Some(rhs) = i128::from(row_line.lower()).checked_neg()
            {
                return self.explain_inequality(row_line.terms(), -1, rhs, None, boxes, touched);
            }

            None
        }

        pub(super) fn explain_line_implication(
            &self,
            row_line: &analysis::Line<'_>,
            conclusion: literal::Literal,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            touched: &mut u64,
        ) -> Option<Vec<literal::Literal>> {
            let open = row_line.steering();
            let mut coeff = None;
            for &(id, a) in row_line.terms() {
                if *touched >= self.max_reads {
                    return None;
                }
                *touched = touched.saturating_add(1);
                if id == conclusion.column() {
                    coeff = Some(a);
                    break;
                }
            }
            let coeff = coeff?;
            if coeff == 0 {
                return None;
            }
            // Pick the unique row side that bounds `conclusion.column()` on `conclusion.side()`.
            let uses_upper = matches!(
                (conclusion.side(), coeff > 0),
                (bound::Side::Upper, true) | (bound::Side::Lower, false)
            );
            if uses_upper {
                if open.upper {
                    return None;
                }
                self.explain_inequality(
                    row_line.terms(),
                    1,
                    i128::from(row_line.upper()),
                    Some(conclusion),
                    boxes,
                    touched,
                )
            } else {
                if open.lower {
                    return None;
                }
                let rhs = i128::from(row_line.lower()).checked_neg()?;
                self.explain_inequality(row_line.terms(), -1, rhs, Some(conclusion), boxes, touched)
            }
        }

        // Core exact `i128` linear explanation with greedy bound widening (Achterberg 2007 §10.4).
        // Inequality is `sum_j (sign * a_j) x_j <= rhs` (`sign` is `+1` or `-1`).
        // If `conclusion` is `None`, explains infeasibility over `boxes`.
        // If `conclusion` is `Some(L)`, explains why `L` is forced on integer column `L.column()`
        // (equivalently, infeasibility when `L.column()` is clamped to `L.negated()`).
        pub(super) fn explain_inequality(
            &self,
            terms: &[(column::Id, i64)],
            sign: i128,
            rhs: i128,
            conclusion: Option<literal::Literal>,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            touched: &mut u64,
        ) -> Option<Vec<literal::Literal>> {
            if *touched >= self.max_reads {
                return None;
            }
            *touched = touched.saturating_add(terms.len() as u64);
            let analysis = self.lp.analysis();
            let node_trail = self.lp.trail();
            let base = node_trail.base();

            let forced_neg = match conclusion {
                Some(lit) => {
                    if analysis.integrality(lit.column()) != Some(core_column::Integrality::Integer)
                    {
                        return None;
                    }
                    Some(lit.negated()?)
                }
                None => None,
            };

            struct TermState {
                col: column::Id,
                coeff: i128,
                req_side: bound::Side,
                cur_val: i64,
                base_val: Option<i64>,
                is_integer: bool,
                tighter_than_base: bool,
            }

            let mut min_activity = 0_i128;
            let mut active_terms: Vec<TermState> = Vec::with_capacity(terms.len());
            let mut saw_forced = forced_neg.is_none();

            for &(col, a_raw) in terms {
                let c = i128::from(a_raw).checked_mul(sign)?;
                if c == 0 {
                    continue;
                }
                if let Some(neg) = forced_neg
                    && col == neg.column()
                {
                    // Verify sign aligns with `neg.side()`: `Lower` requires `c > 0`, `Upper` requires `c < 0`.
                    let aligns = match neg.side() {
                        bound::Side::Lower => c > 0,
                        bound::Side::Upper => c < 0,
                    };
                    if !aligns {
                        return None;
                    }
                    let contrib = c.checked_mul(i128::from(neg.value()))?;
                    min_activity = min_activity.checked_add(contrib)?;
                    saw_forced = true;
                    continue;
                }

                let cur = trail::read_box(boxes, node_trail, col);
                let steer = node_trail.steered(col).steering(cur);
                let req_side = if c > 0 {
                    bound::Side::Lower
                } else {
                    bound::Side::Upper
                };
                let cur_val = match req_side {
                    bound::Side::Lower => {
                        if steer.lower {
                            return None;
                        }
                        cur.0
                    }
                    bound::Side::Upper => {
                        if steer.upper {
                            return None;
                        }
                        cur.1
                    }
                };

                let contrib = c.checked_mul(i128::from(cur_val))?;
                min_activity = min_activity.checked_add(contrib)?;

                let base_box = base.get(col.slot()).copied()?;
                let base_steer = node_trail.steered(col).steering(base_box);
                let base_val = match req_side {
                    bound::Side::Lower => (!base_steer.lower).then_some(base_box.0),
                    bound::Side::Upper => (!base_steer.upper).then_some(base_box.1),
                };
                let tighter_than_base = match (req_side, base_val) {
                    (_, None) => true,
                    (bound::Side::Lower, Some(b)) => cur_val > b,
                    (bound::Side::Upper, Some(b)) => cur_val < b,
                };
                let is_integer =
                    analysis.integrality(col) == Some(core_column::Integrality::Integer);

                active_terms.push(TermState {
                    col,
                    coeff: c,
                    req_side,
                    cur_val,
                    base_val,
                    is_integer,
                    tighter_than_base,
                });
            }

            if !saw_forced {
                return None;
            }
            let target = rhs.checked_add(1)?;
            let mut slack = min_activity.checked_sub(target)?;
            if slack < 0 {
                return None;
            }

            // Pass 1: Continuous columns tighter than base MUST be relaxed all the way to base,
            // otherwise bail out cleanly (clauses only carry integer bound literals).
            for term in &mut active_terms {
                if !term.tighter_than_base || term.is_integer {
                    continue;
                }
                let base_v = term.base_val?;
                let abs_c = term.coeff.checked_abs()?;
                let gap = match term.req_side {
                    bound::Side::Lower => {
                        i128::from(term.cur_val).checked_sub(i128::from(base_v))?
                    }
                    bound::Side::Upper => {
                        i128::from(base_v).checked_sub(i128::from(term.cur_val))?
                    }
                };
                let cost = abs_c.checked_mul(gap)?;
                if cost > slack {
                    return None;
                }
                slack = slack.checked_sub(cost)?;
                term.cur_val = base_v;
                term.tighter_than_base = false;
            }

            // Pass 2: Greedily drop non-base integer premises back to base whenever slack covers them.
            for term in &mut active_terms {
                if !term.tighter_than_base || slack == 0 {
                    continue;
                }
                let Some(base_v) = term.base_val else {
                    continue;
                };
                let Some(abs_c) = term.coeff.checked_abs() else {
                    continue;
                };
                let Some(gap) = (match term.req_side {
                    bound::Side::Lower => i128::from(term.cur_val).checked_sub(i128::from(base_v)),
                    bound::Side::Upper => i128::from(base_v).checked_sub(i128::from(term.cur_val)),
                }) else {
                    continue;
                };
                if let Some(cost) = abs_c.checked_mul(gap)
                    && cost <= slack
                {
                    slack = slack.checked_sub(cost)?;
                    term.cur_val = base_v;
                    term.tighter_than_base = false;
                }
            }

            // Pass 3: Partially widen remaining integer premises using leftover slack.
            for term in &mut active_terms {
                if !term.tighter_than_base || slack == 0 {
                    continue;
                }
                let Some(abs_c) = term.coeff.checked_abs() else {
                    continue;
                };
                if abs_c == 0 || slack < abs_c {
                    continue;
                }
                let max_delta = slack / abs_c;
                if max_delta <= 0 {
                    continue;
                }
                let new_val_i128 = match term.req_side {
                    bound::Side::Lower => {
                        let candidate = i128::from(term.cur_val).checked_sub(max_delta)?;
                        match term.base_val {
                            Some(b) => candidate.max(i128::from(b)),
                            None => candidate.max(i128::from(i64::MIN)),
                        }
                    }
                    bound::Side::Upper => {
                        let candidate = i128::from(term.cur_val).checked_add(max_delta)?;
                        match term.base_val {
                            Some(b) => candidate.min(i128::from(b)),
                            None => candidate.min(i128::from(i64::MAX)),
                        }
                    }
                };
                let Ok(new_val) = i64::try_from(new_val_i128) else {
                    continue;
                };
                let actual_delta = match term.req_side {
                    bound::Side::Lower => {
                        i128::from(term.cur_val).checked_sub(i128::from(new_val))?
                    }
                    bound::Side::Upper => {
                        i128::from(new_val).checked_sub(i128::from(term.cur_val))?
                    }
                };
                if actual_delta > 0 {
                    let cost = abs_c.checked_mul(actual_delta)?;
                    if cost <= slack {
                        slack = slack.checked_sub(cost)?;
                        term.cur_val = new_val;
                        if term.base_val == Some(new_val) {
                            term.tighter_than_base = false;
                        }
                    }
                }
            }

            // Exact self-verification: recompute min activity from the widened premises + base bounds
            // and confirm the contradiction/implication still holds in exact `i128`.
            let mut check_activity = match forced_neg {
                Some(neg) => {
                    let (_, a_raw) = terms.iter().find(|(id, _)| *id == neg.column())?;
                    let c = i128::from(*a_raw).checked_mul(sign)?;
                    c.checked_mul(i128::from(neg.value()))?
                }
                None => 0_i128,
            };
            let mut result = Vec::new();
            for term in &active_terms {
                let val = if term.tighter_than_base {
                    result.push(literal::Literal::new(term.col, term.req_side, term.cur_val));
                    term.cur_val
                } else {
                    term.base_val?
                };
                let contrib = term.coeff.checked_mul(i128::from(val))?;
                check_activity = check_activity.checked_add(contrib)?;
            }
            debug_assert!(
                check_activity >= target,
                "widened premises must still force exact i128 contradiction"
            );
            if check_activity < target {
                return None;
            }

            Some(result)
        }

        // Computes the exact integer `(from, to)` implied on `column` by `row_line` over `boxes`.
        pub(super) fn column_bounds_from_line(
            &self,
            row_line: &analysis::Line<'_>,
            column: column::Id,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            touched: &mut u64,
        ) -> Option<(i64, i64)> {
            let node_trail = self.lp.trail();
            let open = row_line.steering();
            if open.lower || open.upper {
                return None;
            }
            let mut rest_least = 0_i128;
            let mut rest_most = 0_i128;
            let mut coeff = 0_i128;
            for &(id, a_raw) in row_line.terms() {
                if *touched >= self.max_reads {
                    return None;
                }
                *touched = touched.saturating_add(1);
                if id == column {
                    coeff = i128::from(a_raw);
                    continue;
                }
                let cur = trail::read_box(boxes, node_trail, id);
                let steer = node_trail.steered(id).steering(cur);
                if steer.lower || steer.upper {
                    return None;
                }
                let a = i128::from(a_raw);
                let low = a.checked_mul(i128::from(cur.0))?;
                let high = a.checked_mul(i128::from(cur.1))?;
                rest_least = rest_least.checked_add(low.min(high))?;
                rest_most = rest_most.checked_add(low.max(high))?;
            }
            if coeff == 0 {
                return None;
            }
            let lower = i128::from(row_line.lower());
            let upper = i128::from(row_line.upper());
            let from_num = lower.checked_sub(rest_most)?;
            let to_num = upper.checked_sub(rest_least)?;
            // Reject `i128::MIN` before `Rounding::{up, down}` perform negation in `i128`.
            from_num.checked_neg()?;
            to_num.checked_neg()?;
            let kind = core_column::Integrality::Integer;
            let (from, to) = match coeff > 0 {
                true => (
                    propagation::Rounding::up(from_num, coeff, kind),
                    propagation::Rounding::down(to_num, coeff, kind),
                ),
                false => (
                    propagation::Rounding::up(to_num, coeff, kind),
                    propagation::Rounding::down(from_num, coeff, kind),
                ),
            };

            Some((i64::try_from(from).ok()?, i64::try_from(to).ok()?))
        }
    }
}
mod trail {
    //! Sparse per-depth box overlays, conflict seeding, and reason validity scoping for first-UIP trail resolution.
    //!
    //! # References
    //!
    //! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeMap;

    use milp_core::cut;
    use milp_core::lp::analysis;
    use milp_core::lp::row as lp_row;
    use milp_core::lp::{self, column, propagation, trail};
    use milp_core::model::column as core_column;
    use milp_core::space::validity;
    use milp_simplex::{bound, column as engine_column};

    use crate::conflict::clause::literal;

    pub(super) struct TrailItem {
        pub(super) column: column::Id,
        pub(super) side: bound::Side,
        pub(super) value: i64,
        pub(super) previous: i64,
        pub(super) reason: trail::Reason,
        pub(super) depth: u32,
        pub(super) start: usize,
    }

    pub(super) struct CombinedTrail<'a> {
        lp: &'a lp::NodeLp,
        log: &'a [propagation::Derived],
        depth: u32,
    }

    impl<'a> CombinedTrail<'a> {
        pub(super) fn new(
            lp: &'a lp::NodeLp,
            log: &'a [propagation::Derived],
            depth: u32,
        ) -> CombinedTrail<'a> {
            CombinedTrail { lp, log, depth }
        }

        pub(super) fn len(&self) -> usize {
            self.lp
                .trail()
                .entries()
                .len()
                .saturating_add(self.log.len())
        }

        pub(super) fn get(&self, index: usize) -> Option<TrailItem> {
            let base_len = self.lp.trail().entries().len();
            if let Some(entry) = self.lp.trail().entries().get(index) {
                return Some(TrailItem {
                    column: entry.change().column(),
                    side: entry.change().side(),
                    value: entry.change().value(),
                    previous: entry.previous(),
                    reason: entry.reason(),
                    depth: entry.depth(),
                    start: entry.start(),
                });
            }
            let derived = self.log.get(index.checked_sub(base_len)?)?;
            let reason = match derived.source() {
                propagation::Line::Held(row) => trail::Reason::Model(row),
                propagation::Line::Row(id) => match self.lp.record_of(id) {
                    Some(record) => trail::Reason::Pool(record),
                    None => self
                        .lp
                        .formulation()
                        .rows()
                        .binary_search_by_key(&id, lp_row::Row::id)
                        .ok()
                        .and_then(|pos| self.lp.formulation().rows().get(pos))
                        .and_then(|row| match row.origin() {
                            lp_row::Origin::Problem(pid) => Some(trail::Reason::Model(pid)),
                            lp_row::Origin::Cut => None,
                        })
                        .unwrap_or(trail::Reason::Appended(id)),
                },
            };

            Some(TrailItem {
                column: derived.column(),
                side: derived.side(),
                value: derived.value(),
                previous: derived.previous(),
                reason,
                depth: self.depth,
                start: base_len.saturating_add(derived.start()),
            })
        }
    }

    pub(super) struct PremiseSet<'a> {
        trail: &'a trail::Trail,
        before_level: &'a BTreeMap<column::Id, (i64, i64)>,
        map: BTreeMap<literal::SideKey, i64>,
        at_current: usize,
    }

    impl<'a> PremiseSet<'a> {
        pub(super) fn new(
            trail: &'a trail::Trail,
            before_level: &'a BTreeMap<column::Id, (i64, i64)>,
        ) -> PremiseSet<'a> {
            PremiseSet {
                trail,
                before_level,
                map: BTreeMap::new(),
                at_current: 0,
            }
        }

        pub(super) fn len(&self) -> usize {
            self.map.len()
        }

        pub(super) fn is_empty(&self) -> bool {
            self.map.is_empty()
        }

        pub(super) fn at_current_depth(&self) -> usize {
            self.at_current
        }

        pub(super) fn get(&self, col: column::Id, side: bound::Side) -> Option<i64> {
            self.map.get(&literal::SideKey::new(col, side)).copied()
        }

        pub(super) fn iter(&self) -> impl Iterator<Item = (&literal::SideKey, &i64)> {
            self.map.iter()
        }

        // Inserts a required premise bound into the conflict conjunction, keeping the stronger
        // (tighter) premise bound when `(col, side)` is already present.
        pub(super) fn insert(&mut self, lit: literal::Literal) {
            let (col, side, val) = (lit.column(), lit.side(), lit.value());
            if self.is_met_by_base(col, side, val) {
                return;
            }
            let key = literal::SideKey::new(col, side);
            if let Some(&old) = self.map.get(&key) {
                let merged = match side {
                    bound::Side::Lower => old.max(val),
                    bound::Side::Upper => old.min(val),
                };
                if merged == old {
                    return;
                }
                let was_current = self.is_at_current(col, side, old);
                let now_current = self.is_at_current(col, side, merged);
                if !was_current && now_current {
                    self.at_current = self.at_current.saturating_add(1);
                } else if was_current && !now_current {
                    self.at_current = self.at_current.saturating_sub(1);
                }
                self.map.insert(key, merged);
            } else {
                if self.is_at_current(col, side, val) {
                    self.at_current = self.at_current.saturating_add(1);
                }
                self.map.insert(key, val);
            }
        }

        pub(super) fn remove(&mut self, col: column::Id, side: bound::Side) {
            if let Some(old) = self.map.remove(&literal::SideKey::new(col, side))
                && self.is_at_current(col, side, old)
            {
                self.at_current = self.at_current.saturating_sub(1);
            }
        }

        fn is_at_current(&self, col: column::Id, side: bound::Side, val: i64) -> bool {
            let before = read_box(self.before_level, self.trail, col);
            let steered = self.trail.steered(col);
            !bound_met(val, side, before, steered)
        }

        fn is_met_by_base(&self, col: column::Id, side: bound::Side, val: i64) -> bool {
            let Some(&base_box) = self.trail.base().get(col.slot()) else {
                return false;
            };
            let steered = self.trail.steered(col);
            bound_met(val, side, base_box, steered)
        }
    }

    pub(super) fn read_box(
        overlay: &BTreeMap<column::Id, (i64, i64)>,
        trail: &trail::Trail,
        col: column::Id,
    ) -> (i64, i64) {
        overlay
            .get(&col)
            .copied()
            .or_else(|| trail.current(col))
            .unwrap_or((0, 0))
    }

    pub(super) fn set_box(
        overlay: &mut BTreeMap<column::Id, (i64, i64)>,
        trail: &trail::Trail,
        col: column::Id,
        side: bound::Side,
        value: i64,
    ) {
        let entry = overlay
            .entry(col)
            .or_insert_with(|| trail.current(col).unwrap_or((0, 0)));
        match side {
            bound::Side::Lower => entry.0 = value,
            bound::Side::Upper => entry.1 = value,
        }
    }

    pub(super) fn bound_met(
        val: i64,
        side: bound::Side,
        bounds: (i64, i64),
        steered: trail::Steered,
    ) -> bool {
        let steer: engine_column::Steering = steered.steering(bounds);
        match side {
            bound::Side::Lower => !steer.lower && bounds.0 >= val,
            bound::Side::Upper => !steer.upper && bounds.1 <= val,
        }
    }

    impl<'a> super::Resolver<'a> {
        pub(super) fn seed_propagation(
            &self,
            source: propagation::Emptied,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            premises: &mut PremiseSet<'_>,
            scope: &mut literal::Scope,
            touched: &mut u64,
        ) -> bool {
            let analysis = self.lp.analysis();
            match source {
                propagation::Emptied::Line { line, .. } => {
                    let Some(row_line) = analysis.line_of(line) else {
                        return false;
                    };
                    let Some(row_scope) = self.line_scope(&row_line) else {
                        return false;
                    };
                    let Some(extracted) =
                        self.explain_line_contradiction(&row_line, boxes, touched)
                    else {
                        return false;
                    };
                    *scope = scope.join(row_scope);
                    self.add_all_integer(extracted, premises)
                }
                propagation::Emptied::Column { column, line, .. } => {
                    if analysis.integrality(column) != Some(core_column::Integrality::Integer) {
                        return false;
                    }
                    let Some(row_line) = analysis.line_of(line) else {
                        return false;
                    };
                    let Some(row_scope) = self.line_scope(&row_line) else {
                        return false;
                    };
                    // First try direct row-activity contradiction.
                    if let Some(extracted) =
                        self.explain_line_contradiction(&row_line, boxes, touched)
                    {
                        *scope = scope.join(row_scope);
                        return self.add_all_integer(extracted, premises);
                    }

                    let cur = read_box(boxes, self.lp.trail(), column);
                    let steer = self.lp.trail().steered(column).steering(cur);
                    // Subcase 1: row forces `column >= cur.1 + 1`, contradicting finite `column <= cur.1`.
                    if !steer.upper
                        && let Some(above) = cur.1.checked_add(1)
                        && let Some(extracted) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Lower, above),
                            boxes,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope);
                        premises.insert(literal::Literal::new(column, bound::Side::Upper, cur.1));
                        return self.add_all_integer(extracted, premises);
                    }
                    // Subcase 2: row forces `column <= cur.0 - 1`, contradicting finite `column >= cur.0`.
                    if !steer.lower
                        && let Some(below) = cur.0.checked_sub(1)
                        && let Some(extracted) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Upper, below),
                            boxes,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope);
                        premises.insert(literal::Literal::new(column, bound::Side::Lower, cur.0));
                        return self.add_all_integer(extracted, premises);
                    }
                    // Subcase 3: integer rounding on a two-sided row forces `from > to` inside `[cur.0, cur.1]`.
                    if let Some((from, to)) =
                        self.column_bounds_from_line(&row_line, column, boxes, touched)
                        && from > to
                        && let Some(from_minus_1) = from.checked_sub(1)
                        && let Some(p_lo) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Lower, from),
                            boxes,
                            touched,
                        )
                        && let Some(p_hi) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Upper, from_minus_1),
                            boxes,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope);
                        return self.add_all_integer(p_lo, premises)
                            && self.add_all_integer(p_hi, premises);
                    }

                    false
                }
            }
        }

        pub(super) fn seed_clause(
            &self,
            id: trail::ClauseRef,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            premises: &mut PremiseSet<'_>,
            scope: &mut literal::Scope,
            touched: &mut u64,
        ) -> bool {
            let Some(clause) = self.clauses.get(id) else {
                return false;
            };
            let mut extracted = Vec::with_capacity(clause.literals().len());
            for &lit in clause.literals() {
                if *touched >= self.max_reads {
                    return false;
                }
                *touched = touched.saturating_add(1);
                let cur = read_box(boxes, self.lp.trail(), lit.column());
                let steer = self.lp.trail().steered(lit.column()).steering(cur);
                if lit.evaluate(cur, steer) != literal::State::Falsified {
                    return false;
                }
                let Some(neg) = lit.negated() else {
                    return false;
                };
                extracted.push(neg);
            }
            *scope = scope.join(clause.scope());

            self.add_all_integer(extracted, premises)
        }

        pub(super) fn seed_conflict_row(
            &self,
            at: cut::ConflictRef,
            boxes: &BTreeMap<column::Id, (i64, i64)>,
            premises: &mut PremiseSet<'_>,
            scope: &mut literal::Scope,
            touched: &mut u64,
        ) -> bool {
            let Some((row, validity)) = self.pool.conflict_row(at) else {
                return false;
            };
            let Some(row_scope) = self.validity_scope(validity, trail::RangeSource::Model) else {
                return false;
            };
            // Conflict row is `sum a_j x_j >= lower` <=> `sum (-a_j) x_j <= -lower`.
            let Some(rhs) = i128::from(row.lower()).checked_neg() else {
                return false;
            };
            let Some(extracted) =
                self.explain_inequality(row.terms(), -1, rhs, None, boxes, touched)
            else {
                return false;
            };
            *scope = scope.join(row_scope);

            self.add_all_integer(extracted, premises)
        }

        pub(super) fn line_scope(&self, row_line: &analysis::Line<'_>) -> Option<literal::Scope> {
            let validity = row_line.validity()?;
            self.validity_scope(validity, row_line.source())
        }

        pub(super) fn validity_scope(
            &self,
            validity: validity::Validity,
            source: trail::RangeSource,
        ) -> Option<literal::Scope> {
            if validity.region() != validity::Region::Global
                || !validity.reach().holds_at(self.level)
            {
                return None;
            }
            let reach_scope = match validity.reach() {
                validity::Reach::AllLevels | validity::Reach::After(_) => literal::Scope::Global,
                validity::Reach::Level(_) => literal::Scope::Level,
            };
            let source_scope = match source {
                trail::RangeSource::Model | trail::RangeSource::Held(_) => literal::Scope::Global,
                trail::RangeSource::Cap(_) => literal::Scope::Level,
            };

            Some(reach_scope.join(source_scope))
        }

        fn add_all_integer(
            &self,
            lits: Vec<literal::Literal>,
            premises: &mut PremiseSet<'_>,
        ) -> bool {
            let analysis = self.lp.analysis();
            for lit in lits {
                if analysis.integrality(lit.column()) != Some(core_column::Integrality::Integer) {
                    return false;
                }
                premises.insert(lit);
            }

            true
        }
    }
}

use std::collections::BTreeMap;

use milp_core::cut;
use milp_core::cut::pool;
use milp_core::lp::structure::store;
use milp_core::lp::trail as lp_trail;
use milp_core::lp::{self, column, propagation};
use milp_core::model::column as core_column;
use milp_core::model::level;
use milp_simplex::bound;

use crate::conflict::clause;
use crate::conflict::clause::literal;

// Exact first-UIP conflict resolver over `NodeLp`'s bound trail, model/cut rows, stored
// cliques/implications, and learned bound clauses. Pure exact `i128` arithmetic throughout.
pub(crate) struct Resolver<'a> {
    lp: &'a lp::NodeLp,
    pool: &'a pool::CutPool,
    store: &'a store::Store,
    clauses: &'a clause::ClauseStore,
    level: level::Id,
    max_steps: usize,
    max_reads: u64,
}

impl<'a> Resolver<'a> {
    pub(crate) const MAX_STEPS: usize = 256;

    pub(crate) fn new(
        lp: &'a lp::NodeLp,
        pool: &'a pool::CutPool,
        store: &'a store::Store,
        clauses: &'a clause::ClauseStore,
        level: level::Id,
        max_reads: u64,
    ) -> Resolver<'a> {
        Resolver {
            lp,
            pool,
            store,
            clauses,
            level,
            max_steps: Resolver::MAX_STEPS,
            max_reads,
        }
    }

    pub(crate) fn resolve(&self, conflict: Conflict<'_>, depth: u32) -> Outcome {
        if depth == 0 || self.max_reads == 0 {
            return Outcome::empty(0, 0);
        }

        let log = match conflict {
            Conflict::Propagation { log, .. } => log,
            Conflict::Clause { .. } | Conflict::Row { .. } => &[],
        };
        let view = trail::CombinedTrail::new(self.lp, log, depth);
        let total_len = view.len();
        let mut touched = 0_u64;
        let mut steps = 0_u64;

        // Build overlays for boxes at the conflict point and just before `depth` began, touching
        // only columns modified at `depth` (never cloning the full column box table).
        let mut current: BTreeMap<column::Id, (i64, i64)> = BTreeMap::new();
        for derived in log {
            let col = derived.column();
            let entry = current
                .entry(col)
                .or_insert_with(|| self.lp.trail().current(col).unwrap_or((0, 0)));
            match derived.side() {
                bound::Side::Lower => entry.0 = derived.value(),
                bound::Side::Upper => entry.1 = derived.value(),
            }
            touched = touched.saturating_add(1);
            if touched >= self.max_reads {
                return Outcome::empty(touched, steps);
            }
        }

        let mut level_start = total_len;
        let mut before_level = current.clone();
        while level_start > 0 {
            let prev_idx = level_start.saturating_sub(1);
            let Some(item) = view.get(prev_idx) else {
                break;
            };
            if item.depth != depth {
                break;
            }
            level_start = prev_idx;
            trail::set_box(
                &mut before_level,
                self.lp.trail(),
                item.column,
                item.side,
                item.previous,
            );
            touched = touched.saturating_add(1);
            if touched >= self.max_reads {
                return Outcome::empty(touched, steps);
            }
        }

        let mut premises = trail::PremiseSet::new(self.lp.trail(), &before_level);
        let mut scope = literal::Scope::Global;

        // Seed initial conflict premises.
        let seeded = match conflict {
            Conflict::Propagation { source, .. } => {
                self.seed_propagation(source, &current, &mut premises, &mut scope, &mut touched)
            }
            Conflict::Clause { id } => {
                self.seed_clause(id, &current, &mut premises, &mut scope, &mut touched)
            }
            Conflict::Row { at } => {
                self.seed_conflict_row(at, &current, &mut premises, &mut scope, &mut touched)
            }
        };
        if !seeded {
            return Outcome::empty(touched, steps);
        }

        let max_premises = self.clauses.max_width().saturating_mul(4);
        if premises.len() > max_premises {
            return Outcome::empty(touched, steps);
        }

        // First-UIP backward trail walk over entries at `depth`.
        let mut idx = total_len;
        while premises.at_current_depth() > 1
            && idx > level_start
            && (steps as usize) < self.max_steps
            && touched < self.max_reads
        {
            idx = idx.saturating_sub(1);
            let Some(item) = view.get(idx) else {
                break;
            };
            touched = touched.saturating_add(1);

            let box_after = trail::read_box(&current, self.lp.trail(), item.column);
            trail::set_box(
                &mut current,
                self.lp.trail(),
                item.column,
                item.side,
                item.previous,
            );
            let box_before = trail::read_box(&current, self.lp.trail(), item.column);

            let Some(req_val) = premises.get(item.column, item.side) else {
                continue;
            };
            let steered = self.lp.trail().steered(item.column);
            let met_before = trail::bound_met(req_val, item.side, box_before, steered);
            let met_after = trail::bound_met(req_val, item.side, box_after, steered);
            if met_before || !met_after {
                continue;
            }

            // `item` is the unique trail entry crossing `req_val`. Temporarily rewind `start..idx`
            // if this entry's row reading began earlier in the same pass.
            let mut rewound = Vec::new();
            if item.start < idx {
                if item.start < level_start {
                    continue;
                }
                for back in (item.start..idx).rev() {
                    touched = touched.saturating_add(2);
                    if touched >= self.max_reads {
                        return Outcome::empty(touched, steps);
                    }
                    if let Some(earlier) = view.get(back) {
                        trail::set_box(
                            &mut current,
                            self.lp.trail(),
                            earlier.column,
                            earlier.side,
                            earlier.previous,
                        );
                        rewound.push((earlier.column, earlier.side, earlier.value));
                    }
                }
            }

            let explained = self.explain_entry(
                item.reason,
                literal::Literal::new(item.column, item.side, req_val),
                &current,
                &mut touched,
            );

            // Restore `start..idx` so `current` stays exact at `idx`.
            for &(col, side, val) in rewound.iter().rev() {
                trail::set_box(&mut current, self.lp.trail(), col, side, val);
            }

            let Some((new_premises, reason_scope)) = explained else {
                continue;
            };

            // Verify every extracted premise is on an integer column before mutating.
            let all_integer = new_premises.iter().all(|lit| {
                self.lp.analysis().integrality(lit.column())
                    == Some(core_column::Integrality::Integer)
            });
            if !all_integer {
                continue;
            }

            premises.remove(item.column, item.side);
            scope = scope.join(reason_scope);
            for lit in new_premises {
                premises.insert(lit);
            }
            steps = steps.saturating_add(1);
            if premises.len() > max_premises {
                return Outcome::empty(touched, steps);
            }
        }

        // Convert surviving premises into the negated disjunction.
        if premises.is_empty() {
            return Outcome::empty(touched, steps);
        }
        let mut literals = Vec::with_capacity(premises.len());
        for (&key, &val) in premises.iter() {
            if self.lp.analysis().integrality(key.column) != Some(core_column::Integrality::Integer)
            {
                return Outcome::empty(touched, steps);
            }
            let Some(neg) = literal::Literal::new(key.column, key.side, val).negated() else {
                return Outcome::empty(touched, steps);
            };
            literals.push(neg);
        }
        let Some(normalized) = literal::normalize_disjunction(literals) else {
            return Outcome::empty(touched, steps);
        };
        if normalized.is_empty() || normalized.len() > self.clauses.max_width() {
            return Outcome::empty(touched, steps);
        }

        Outcome {
            clause: Some((normalized, scope)),
            touched,
            steps,
        }
    }

    fn explain_entry(
        &self,
        entry_reason: lp_trail::Reason,
        conclusion: literal::Literal,
        boxes: &BTreeMap<column::Id, (i64, i64)>,
        touched: &mut u64,
    ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
        let analysis = self.lp.analysis();
        match entry_reason {
            lp_trail::Reason::Model(row_id) => {
                let row_line = analysis.problem_line(row_id)?;
                let row_scope = self.line_scope(&row_line)?;
                let premises =
                    self.explain_line_implication(&row_line, conclusion, boxes, touched)?;
                Some((premises, row_scope))
            }
            lp_trail::Reason::Pool(cut::RowRef::Conflict(at)) => {
                let (row, validity) = self.pool.conflict_row(at)?;
                let row_scope = self.validity_scope(validity, lp_trail::RangeSource::Model)?;
                let rhs = i128::from(row.lower()).checked_neg()?;
                let premises = self.explain_inequality(
                    row.terms(),
                    -1,
                    rhs,
                    Some(conclusion),
                    boxes,
                    touched,
                )?;
                Some((premises, row_scope))
            }
            lp_trail::Reason::Pool(row_ref) => {
                let engine_row = self.lp.row(row_ref)?;
                let id = self.lp.current(engine_row).ok()?;
                let row_line = analysis.line(id)?;
                let row_scope = self.line_scope(&row_line)?;
                let premises =
                    self.explain_line_implication(&row_line, conclusion, boxes, touched)?;
                Some((premises, row_scope))
            }
            lp_trail::Reason::Appended(id) => {
                let row_line = analysis.line(id)?;
                let row_scope = self.line_scope(&row_line)?;
                let premises =
                    self.explain_line_implication(&row_line, conclusion, boxes, touched)?;
                Some((premises, row_scope))
            }
            lp_trail::Reason::Clause(cid) => {
                let cl = self.clauses.get(cid)?;
                let mut matched = false;
                let mut premises = Vec::with_capacity(cl.literals().len().saturating_sub(1));
                for &lit in cl.literals() {
                    if *touched >= self.max_reads {
                        return None;
                    }
                    *touched = touched.saturating_add(1);
                    let implies_conclusion = lit.column() == conclusion.column()
                        && lit.side() == conclusion.side()
                        && match conclusion.side() {
                            bound::Side::Lower => lit.value() >= conclusion.value(),
                            bound::Side::Upper => lit.value() <= conclusion.value(),
                        };
                    if !matched && implies_conclusion {
                        matched = true;
                        continue;
                    }
                    let cur = trail::read_box(boxes, self.lp.trail(), lit.column());
                    let steer = self.lp.trail().steered(lit.column()).steering(cur);
                    if lit.evaluate(cur, steer) != literal::State::Falsified {
                        return None;
                    }
                    premises.push(lit.negated()?);
                }
                matched.then_some((premises, cl.scope()))
            }
            lp_trail::Reason::Clique(_) | lp_trail::Reason::Implication(_) => {
                let expansion = self.store.expand(entry_reason)?;
                let exp_scope =
                    self.validity_scope(expansion.validity(), lp_trail::RangeSource::Model)?;
                for support in expansion.rows() {
                    if *touched >= self.max_reads {
                        return None;
                    }
                    *touched = touched.saturating_add(1);
                    let Some(row_line) = analysis.problem_line(support.row()) else {
                        continue;
                    };
                    let Some(row_scope) = self.line_scope(&row_line) else {
                        continue;
                    };
                    if let Some(premises) =
                        self.explain_line_implication(&row_line, conclusion, boxes, touched)
                    {
                        return Some((premises, exp_scope.join(row_scope)));
                    }
                }
                None
            }
            lp_trail::Reason::Branch
            | lp_trail::Reason::Cap(_)
            | lp_trail::Reason::Fixing(_)
            | lp_trail::Reason::ReducedCost(_)
            | lp_trail::Reason::Objective(_) => None,
        }
    }
}

// Result of one first-UIP resolution attempt, with deterministic work counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) clause: Option<(Vec<literal::Literal>, literal::Scope)>,
    pub(crate) touched: u64,
    pub(crate) steps: u64,
}

// What triggered exact trail conflict resolution at a node of decision depth > 0.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Conflict<'a> {
    Propagation {
        source: propagation::Emptied,
        log: &'a [propagation::Derived],
    },
    Clause {
        id: lp_trail::ClauseRef,
    },
    Row {
        at: cut::ConflictRef,
    },
}

impl Outcome {
    fn empty(touched: u64, steps: u64) -> Outcome {
        Outcome {
            clause: None,
            touched,
            steps,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_core::cut::pool;
    use milp_core::lp::structure::store;
    use milp_core::lp::{self, change, column, formulation, propagation, trail};
    use milp_core::model::column as core_column;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, level};
    use milp_simplex::{bound, column as engine_column, row};

    use crate::conflict::clause;
    use crate::conflict::clause::literal;
    use crate::conflict::resolve;

    fn at<T: Copy>(slice: &[T], idx: usize) -> T {
        *slice.get(idx).unwrap()
    }

    fn build_lp(
        col_specs: &[(i64, i64, core_column::Integrality)],
        row_specs: &[(Vec<(usize, i64)>, row::Range)],
    ) -> (lp::NodeLp, Vec<column::Id>, Vec<core_row::Id>) {
        let mut built = builder::Builder::new();
        let mut mcols = Vec::with_capacity(col_specs.len());
        for &(lo, hi, kind) in col_specs {
            mcols.push(
                built
                    .column(engine_column::Bounds::new(lo, hi).unwrap(), kind)
                    .unwrap(),
            );
        }
        let mut mrows = Vec::with_capacity(row_specs.len());
        for (idx, (terms, r)) in row_specs.iter().enumerate() {
            let mapped = terms.iter().map(|&(c, a)| (at(&mcols, c), a)).collect();
            mrows.push(
                built
                    .row(
                        mapped,
                        *r,
                        core_row::Origin::Model(core_row::Tag::new(idx as u32)),
                    )
                    .unwrap(),
            );
        }
        let obj = built.objective(vec![(at(&mcols, 0), 1)]).unwrap();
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
        let cols = mcols.iter().map(|&c| form.column(c).unwrap()).collect();
        (lp::NodeLp::new(form), cols, mrows)
    }

    // Synthetic 1-UIP test:
    //   x0, x1, x2, x3 in {0, 1}
    //   r0: x0 + x1 <= 1   (if x0 = 1 => x1 <= 0)
    //   r1: x0 + x2 <= 1   (if x0 = 1 => x2 <= 0)
    //   r2: x1 + x2 + x3 >= 1  (if x1 = 0, x2 = 0 => x3 >= 1)
    //   r3: x1 + x2 - x3 >= 0  (contradicts x1 = 0, x2 = 0, x3 = 1!)
    // At depth 1: branch x0 >= 1; r0 => x1 <= 0; r1 => x2 <= 0; r2 => x3 >= 1; r3 wipes out!
    // 1-UIP resolution over {x1 <= 0, x2 <= 0, x3 >= 1} resolves x3, x2, x1 all back to the
    // single UIP `x0 >= 1`, learning the exact unit clause `x0 <= 0`!
    #[test]
    fn first_uip_resolves_multi_step_propagation_chain_to_single_uip() {
        let (mut node_lp, cols, rows) = build_lp(
            &[(0, 1, core_column::Integrality::Integer); 4],
            &[
                (vec![(0, 1), (1, 1)], row::Range::AtMost(1)),
                (vec![(0, 1), (2, 1)], row::Range::AtMost(1)),
                (vec![(1, 1), (2, 1), (3, 1)], row::Range::AtLeast(1)),
                (vec![(1, 1), (2, 1), (3, -1)], row::Range::AtLeast(0)),
            ],
        );
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));

        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x1, bound::Side::Upper, 0)],
                trail::Reason::Model(at(&rows, 0)),
                1,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x2, bound::Side::Upper, 0)],
                trail::Reason::Model(at(&rows, 1)),
                1,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x3, bound::Side::Lower, 1)],
                trail::Reason::Model(at(&rows, 2)),
                1,
            )
            .unwrap();

        let cut_pool = pool::CutPool::new();
        let st = store::Store::default();
        let clauses = clause::ClauseStore::default();
        let resolver = resolve::Resolver::new(
            &node_lp,
            &cut_pool,
            &st,
            &clauses,
            level::Id::new(0),
            65_536,
        );
        let r3_id = node_lp.formulation().ids().row(at(&rows, 3)).unwrap();
        let out = resolver.resolve(
            resolve::Conflict::Propagation {
                source: propagation::Emptied::Line {
                    line: propagation::Line::Row(r3_id),
                    pass: 0,
                },
                log: &[],
            },
            1,
        );

        assert!(
            out.steps >= 3,
            "expected >= 3 resolution steps, got {}",
            out.steps
        );
        let (learned, scope) = out.clause.expect("expected 1-UIP learned clause");
        assert_eq!(scope, literal::Scope::Global);
        assert_eq!(
            learned,
            vec![literal::Literal::new(x0, bound::Side::Upper, 0)]
        );
    }

    // Two-level resolution with a learned clause (`Reason::Clause`) in the chain:
    // Depth 1: branch x0 >= 1
    // Depth 2: branch x1 >= 1; Clause(x0 <= 0 v x1 <= 0 v x2 >= 1) propagates x2 >= 1;
    //          r0: x1 + x2 + x3 <= 2 -> propagates x3 <= 0;
    //          r1: x2 - x3 <= 0 -> contradicts x2 = 1, x3 = 0!
    // Resolving x3 <= 0 via r0 gives {x1 >= 1, x2 >= 1}; resolving x2 >= 1 via Clause gives
    // {x0 >= 1, x1 >= 1} -> 1-UIP at depth 2 is {x0 >= 1 (d1), x1 >= 1 (d2)} -> (x0 <= 0 v x1 <= 0)!
    #[test]
    fn first_uip_resolves_through_clause_reason_and_stops_at_depth_2_uip() {
        let (mut node_lp, cols, rows) = build_lp(
            &[(0, 1, core_column::Integrality::Integer); 4],
            &[
                (vec![(1, 1), (2, 1), (3, 1)], row::Range::AtMost(2)),
                (vec![(2, 1), (3, -1)], row::Range::AtMost(0)),
            ],
        );
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));

        let mut clauses = clause::ClauseStore::default();
        let (cid, _) = clauses.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &BTreeSet::new(),
        );
        let cid = cid.unwrap();

        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x1, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                2,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x2, bound::Side::Lower, 1)],
                trail::Reason::Clause(cid),
                2,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x3, bound::Side::Upper, 0)],
                trail::Reason::Model(at(&rows, 0)),
                2,
            )
            .unwrap();

        let cut_pool = pool::CutPool::new();
        let st = store::Store::default();
        let resolver = resolve::Resolver::new(
            &node_lp,
            &cut_pool,
            &st,
            &clauses,
            level::Id::new(0),
            65_536,
        );
        let r1_id = node_lp.formulation().ids().row(at(&rows, 1)).unwrap();
        let out = resolver.resolve(
            resolve::Conflict::Propagation {
                source: propagation::Emptied::Line {
                    line: propagation::Line::Row(r1_id),
                    pass: 0,
                },
                log: &[],
            },
            2,
        );
        let (learned, scope) = out.clause.expect("expected 1-UIP clause");
        assert_eq!(scope, literal::Scope::Global);
        assert_eq!(
            learned,
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Upper, 0),
            ]
        );
    }

    // Bound widening + continuous-column bailout test:
    // Integer x0 in [0, 10], continuous y in [0, 10].
    // Row r0: 2*x0 + y <= 5.
    // Case 1: y stays at base lower bound 0, x0 >= 8 -> min activity = 16 > 5.
    //   Widening relaxes x0 >= 8 down to x0 >= 3 (since 2*3 + 0 = 6 > 5, whereas 2*2 + 0 = 4 <= 5)!
    //   So learned clause is `x0 <= 2` (NOT `x0 <= 7`!).
    // Case 2: y tightened to y >= 4, x0 >= 1 -> min activity = 6 > 5, slack = 0.
    //   Continuous y cannot be relaxed to base 0 -> bails cleanly (`None`)!
    #[test]
    fn bound_widening_weakens_integer_bounds_and_bails_on_tightened_continuous() {
        let (mut node_lp, cols, rows) = build_lp(
            &[
                (0, 10, core_column::Integrality::Integer),
                (0, 10, core_column::Integrality::Continuous),
            ],
            &[(vec![(0, 2), (1, 1)], row::Range::AtMost(5))],
        );
        let (x0, y) = (at(&cols, 0), at(&cols, 1));
        let r0_id = node_lp.formulation().ids().row(at(&rows, 0)).unwrap();
        let cut_pool = pool::CutPool::new();
        let st = store::Store::default();
        let clauses = clause::ClauseStore::default();

        // Case 1: x0 >= 8 with y at base -> widens to x0 >= 3 -> clause `x0 <= 2`.
        let mark = node_lp.mark();
        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 8)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        let out = resolve::Resolver::new(
            &node_lp,
            &cut_pool,
            &st,
            &clauses,
            level::Id::new(0),
            65_536,
        )
        .resolve(
            resolve::Conflict::Propagation {
                source: propagation::Emptied::Line {
                    line: propagation::Line::Row(r0_id),
                    pass: 0,
                },
                log: &[],
            },
            1,
        );
        let (learned, scope) = out
            .clause
            .expect("widening should succeed with base continuous");
        assert_eq!(scope, literal::Scope::Global);
        assert_eq!(
            learned,
            vec![literal::Literal::new(x0, bound::Side::Upper, 2)]
        );

        // Case 2: y >= 4 (tighter than base 0) and x0 >= 1 -> bails cleanly!
        node_lp.undo(mark).unwrap();
        node_lp
            .tighten(
                &[
                    change::Change::new(y, bound::Side::Lower, 4),
                    change::Change::new(x0, bound::Side::Lower, 1),
                ],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        let out = resolve::Resolver::new(
            &node_lp,
            &cut_pool,
            &st,
            &clauses,
            level::Id::new(0),
            65_536,
        )
        .resolve(
            resolve::Conflict::Propagation {
                source: propagation::Emptied::Line {
                    line: propagation::Line::Row(r0_id),
                    pass: 0,
                },
                log: &[],
            },
            1,
        );
        assert_eq!(out.clause, None);
    }
}
