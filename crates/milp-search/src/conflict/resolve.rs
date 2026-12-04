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

    use std::cmp::Reverse;
    use std::collections::BTreeMap;

    use milp_core::cut;
    use milp_core::lp::analysis;
    use milp_core::lp::{column, propagation, trail as lp_trail};
    use milp_core::model::column as core_column;
    use milp_simplex::bound;

    use crate::conflict::clause::literal;
    use crate::conflict::resolve::trail;

    pub(super) struct ExplainBoxes<'a> {
        pub(super) boxes: &'a BTreeMap<column::Id, (i64, i64)>,
        pub(super) before_level: Option<&'a BTreeMap<column::Id, (i64, i64)>>,
        pub(super) col_depths: Option<&'a BTreeMap<literal::SideKey, u32>>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum LinearExplain {
        Pure(Vec<literal::Literal>, literal::Scope),
        Partial {
            integer_premises: Vec<literal::Literal>,
            remaining_continuous: Vec<(column::Id, bound::Side, i64)>,
            terms: Vec<(column::Id, i128)>,
            rhs: i128,
            scope: literal::Scope,
        },
    }

    struct TermState {
        col: column::Id,
        coeff: i128,
        req_side: bound::Side,
        cur_val: i64,
        base_val: Option<i64>,
        d0_val: Option<i64>,
        d0_scope: literal::Scope,
        is_integer: bool,
        tighter_than_base: bool,
        at_current: bool,
        depth: u32,
    }

    impl<'a> super::Resolver<'a> {
        pub(super) fn explain_line_contradiction(
            &self,
            row_line: &analysis::Line<'_>,
            explain: &ExplainBoxes<'_>,
            touched: &mut u64,
        ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
            let open = row_line.steering();
            if !open.upper
                && let Some(res) = self.explain_inequality(
                    row_line.terms(),
                    1,
                    i128::from(row_line.upper()),
                    None,
                    explain,
                    touched,
                )
            {
                return Some(res);
            }
            if !open.lower
                && let Some(rhs) = i128::from(row_line.lower()).checked_neg()
            {
                return self.explain_inequality(row_line.terms(), -1, rhs, None, explain, touched);
            }

            None
        }

        pub(super) fn explain_line_implication(
            &self,
            row_line: &analysis::Line<'_>,
            conclusion: literal::Literal,
            explain: &ExplainBoxes<'_>,
            touched: &mut u64,
        ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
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
                    explain,
                    touched,
                )
            } else {
                if open.lower {
                    return None;
                }
                let rhs = i128::from(row_line.lower()).checked_neg()?;
                self.explain_inequality(
                    row_line.terms(),
                    -1,
                    rhs,
                    Some(conclusion),
                    explain,
                    touched,
                )
            }
        }

        fn depth_zero_bound(
            node_trail: &lp_trail::Trail,
            col: column::Id,
            side: bound::Side,
            base_val: Option<i64>,
        ) -> Option<(i64, literal::Scope)> {
            let mut best: Option<i64> = base_val;
            let mut scope = literal::Scope::Global;
            let mut tightened = false;
            for entry in node_trail.entries() {
                if entry.depth() != 0 {
                    break;
                }
                if entry.change().column() != col || entry.change().side() != side {
                    continue;
                }
                let val = entry.change().value();
                let tighter = match (side, best) {
                    (_, None) => true,
                    (bound::Side::Lower, Some(b)) => val > b,
                    (bound::Side::Upper, Some(b)) => val < b,
                };
                if tighter {
                    best = Some(val);
                    tightened = true;
                    let entry_scope = match entry.reason() {
                        lp_trail::Reason::Model(_) => literal::Scope::Global,
                        _ => literal::Scope::Level,
                    };
                    scope = scope.join(entry_scope);
                }
            }
            tightened.then_some((best?, scope))
        }

        pub(super) fn explain_inequality_partial(
            &self,
            terms: &[(column::Id, i128)],
            rhs: i128,
            conclusion: Option<literal::Literal>,
            explain: &ExplainBoxes<'_>,
            touched: &mut u64,
        ) -> Option<LinearExplain> {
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

            let mut min_activity = 0_i128;
            let mut active_terms: Vec<TermState> = Vec::with_capacity(terms.len());
            let mut saw_forced = forced_neg.is_none();

            for &(col, c) in terms {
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

                let cur = trail::read_box(explain.boxes, node_trail, col);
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
                let (d0_val, d0_scope) = if !is_integer && tighter_than_base {
                    match Self::depth_zero_bound(node_trail, col, req_side, base_val) {
                        Some((v, sc)) => (Some(v), sc),
                        None => (base_val, literal::Scope::Global),
                    }
                } else {
                    (base_val, literal::Scope::Global)
                };
                let at_current = explain.before_level.is_some_and(|before| {
                    let b = trail::read_box(before, node_trail, col);
                    !trail::bound_met(cur_val, req_side, b, node_trail.steered(col))
                });
                let depth = explain
                    .col_depths
                    .and_then(|map| map.get(&literal::SideKey::new(col, req_side)).copied())
                    .unwrap_or(0);

                active_terms.push(TermState {
                    col,
                    coeff: c,
                    req_side,
                    cur_val,
                    base_val,
                    d0_val,
                    d0_scope,
                    is_integer,
                    tighter_than_base,
                    at_current,
                    depth,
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

            let mut out_scope = literal::Scope::Global;

            // Pass 1: Continuous columns tighter than base/depth-0. Relax to `d0_val` (or `base_val`)
            // when slack suffices; otherwise relax partially as far as `slack` permits.
            let mut unresolved_continuous = false;
            for term in &mut active_terms {
                if !term.tighter_than_base || term.is_integer {
                    continue;
                }
                let Some(abs_c) = term.coeff.checked_abs() else {
                    unresolved_continuous = true;
                    continue;
                };
                if let Some(target_v) = term.d0_val {
                    let gap = match term.req_side {
                        bound::Side::Lower => {
                            i128::from(term.cur_val).checked_sub(i128::from(target_v))?
                        }
                        bound::Side::Upper => {
                            i128::from(target_v).checked_sub(i128::from(term.cur_val))?
                        }
                    };
                    if gap <= 0 {
                        term.tighter_than_base = false;
                        out_scope = out_scope.join(term.d0_scope);
                        continue;
                    }
                    if let Some(cost) = abs_c.checked_mul(gap)
                        && cost <= slack
                    {
                        slack = slack.checked_sub(cost)?;
                        term.cur_val = target_v;
                        term.tighter_than_base = false;
                        out_scope = out_scope.join(term.d0_scope);
                        continue;
                    }
                }
                if abs_c > 0 && slack >= abs_c {
                    let max_delta = slack / abs_c;
                    let candidate = match term.req_side {
                        bound::Side::Lower => {
                            let cand = i128::from(term.cur_val).checked_sub(max_delta)?;
                            match term.d0_val {
                                Some(b) => cand.max(i128::from(b)),
                                None => cand.max(i128::from(i64::MIN)),
                            }
                        }
                        bound::Side::Upper => {
                            let cand = i128::from(term.cur_val).checked_add(max_delta)?;
                            match term.d0_val {
                                Some(b) => cand.min(i128::from(b)),
                                None => cand.min(i128::from(i64::MAX)),
                            }
                        }
                    };
                    if let Ok(new_val) = i64::try_from(candidate) {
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
                                if term.d0_val == Some(new_val) {
                                    term.tighter_than_base = false;
                                    out_scope = out_scope.join(term.d0_scope);
                                    continue;
                                }
                            }
                        }
                    }
                }
                unresolved_continuous = true;
            }

            // Sort integer candidate relaxations deterministically: earlier-depth / removable
            // premises first (`at_current == false`), then higher depth, larger |coeff|, smaller col.
            let mut order: Vec<usize> = (0..active_terms.len())
                .filter(|&idx| {
                    active_terms
                        .get(idx)
                        .is_some_and(|term| term.is_integer && term.tighter_than_base)
                })
                .collect();
            order.sort_by(|&left_idx, &right_idx| {
                let (Some(left), Some(right)) =
                    (active_terms.get(left_idx), active_terms.get(right_idx))
                else {
                    return std::cmp::Ordering::Equal;
                };
                (
                    left.at_current,
                    Reverse(left.depth),
                    Reverse(left.coeff.checked_abs().unwrap_or(i128::MAX)),
                    left.col,
                )
                    .cmp(&(
                        right.at_current,
                        Reverse(right.depth),
                        Reverse(right.coeff.checked_abs().unwrap_or(i128::MAX)),
                        right.col,
                    ))
            });

            // Pass 2: Greedily drop non-base integer premises back to base whenever slack covers them.
            for &idx in &order {
                let Some(term) = active_terms.get_mut(idx) else {
                    continue;
                };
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
            for &idx in &order {
                let Some(term) = active_terms.get_mut(idx) else {
                    continue;
                };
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

            // Exact self-verification: recompute min activity from the widened premises + base/d0 bounds
            // and confirm the contradiction/implication still holds in exact `i128`.
            let mut check_activity = match forced_neg {
                Some(neg) => {
                    let (_, c) = terms.iter().find(|(id, _)| *id == neg.column())?;
                    c.checked_mul(i128::from(neg.value()))?
                }
                None => 0_i128,
            };
            let mut integer_premises = Vec::new();
            let mut remaining_continuous = Vec::new();
            for term in &active_terms {
                let val = if term.tighter_than_base {
                    if term.is_integer {
                        integer_premises.push(literal::Literal::new(
                            term.col,
                            term.req_side,
                            term.cur_val,
                        ));
                    } else {
                        remaining_continuous.push((term.col, term.req_side, term.cur_val));
                    }
                    term.cur_val
                } else if term.is_integer {
                    term.base_val?
                } else {
                    term.d0_val.or(term.base_val)?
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

            if !unresolved_continuous && remaining_continuous.is_empty() {
                Some(LinearExplain::Pure(integer_premises, out_scope))
            } else {
                Some(LinearExplain::Partial {
                    integer_premises,
                    remaining_continuous,
                    terms: terms.to_vec(),
                    rhs,
                    scope: out_scope,
                })
            }
        }

        // Attempts 1-step exact Fourier-Motzkin elimination of a single remaining continuous column
        // against the model/pool row on the trail that tightened it.
        fn eliminate_single_continuous(
            &self,
            terms: &[(column::Id, i128)],
            rhs: i128,
            (cont_col, cont_side): (column::Id, bound::Side),
            conclusion: Option<literal::Literal>,
            explain: &ExplainBoxes<'_>,
            touched: &mut u64,
        ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
            let entry = self.lp.trail().entries().iter().rev().find(|entry| {
                entry.depth() > 0
                    && entry.change().column() == cont_col
                    && entry.change().side() == cont_side
            })?;
            let analysis = self.lp.analysis();
            let c1 = terms
                .iter()
                .find(|(id, _)| *id == cont_col)
                .map(|(_, c)| *c)?;
            let mut combined: BTreeMap<column::Id, i128> = BTreeMap::new();
            let (row_scope, rhs2, c2, row2_terms): (
                literal::Scope,
                i128,
                i128,
                Vec<(column::Id, i128)>,
            ) = match entry.reason() {
                lp_trail::Reason::Model(row_id) => {
                    let row_line = analysis.problem_line(row_id)?;
                    Self::align_row_for_cancel(self, &row_line, cont_col, c1)?
                }
                lp_trail::Reason::Pool(cut::RowRef::Conflict(at)) => {
                    let (row, validity) = self.pool.conflict_row(at)?;
                    let row_scope = self.validity_scope(validity, lp_trail::RangeSource::Model)?;
                    let c2_raw = row
                        .terms()
                        .iter()
                        .find(|(id, _)| *id == cont_col)
                        .map(|(_, a)| *a)?;
                    let c2 = i128::from(c2_raw).checked_neg()?;
                    let rhs2 = i128::from(row.lower()).checked_neg()?;
                    let row2_terms = row
                        .terms()
                        .iter()
                        .map(|&(id, a)| Some((id, i128::from(a).checked_neg()?)))
                        .collect::<Option<Vec<_>>>()?;
                    (row_scope, rhs2, c2, row2_terms)
                }
                lp_trail::Reason::Pool(row_ref) => {
                    let engine_row = self.lp.row(row_ref)?;
                    let id = self.lp.current(engine_row).ok()?;
                    let row_line = analysis.line(id)?;
                    Self::align_row_for_cancel(self, &row_line, cont_col, c1)?
                }
                lp_trail::Reason::Appended(id) => {
                    let row_line = analysis.line(id)?;
                    Self::align_row_for_cancel(self, &row_line, cont_col, c1)?
                }
                _ => return None,
            };
            if c1 == 0 || c2 == 0 || (c1 > 0) == (c2 > 0) {
                return None;
            }
            let (w1, w2) = (c2.checked_abs()?, c1.checked_abs()?);
            for &(col, a) in terms {
                let scaled = a.checked_mul(w1)?;
                let entry = combined.entry(col).or_insert(0);
                *entry = entry.checked_add(scaled)?;
            }
            for (col, a) in row2_terms {
                let scaled = a.checked_mul(w2)?;
                let entry = combined.entry(col).or_insert(0);
                *entry = entry.checked_add(scaled)?;
            }
            combined.remove(&cont_col);
            let comb_terms: Vec<(column::Id, i128)> =
                combined.into_iter().filter(|(_, c)| *c != 0).collect();
            let comb_rhs = rhs.checked_mul(w1)?.checked_add(rhs2.checked_mul(w2)?)?;
            if let Some(LinearExplain::Pure(lits, sc)) =
                self.explain_inequality_partial(&comb_terms, comb_rhs, conclusion, explain, touched)
            {
                return Some((lits, row_scope.join(sc)));
            }

            None
        }

        fn align_row_for_cancel(
            &self,
            row_line: &analysis::Line<'_>,
            cont_col: column::Id,
            c1: i128,
        ) -> Option<(literal::Scope, i128, i128, Vec<(column::Id, i128)>)> {
            let row_scope = self.line_scope(row_line)?;
            let a2_raw = row_line
                .terms()
                .iter()
                .find(|(id, _)| *id == cont_col)
                .map(|(_, a)| *a)?;
            let open = row_line.steering();
            let (sign2, rhs2) = match (c1 > 0, a2_raw > 0) {
                (true, true) | (false, false) => {
                    if open.lower {
                        return None;
                    }
                    (-1_i128, i128::from(row_line.lower()).checked_neg()?)
                }
                (true, false) | (false, true) => {
                    if open.upper {
                        return None;
                    }
                    (1_i128, i128::from(row_line.upper()))
                }
            };
            let c2 = i128::from(a2_raw).checked_mul(sign2)?;
            let terms = row_line
                .terms()
                .iter()
                .map(|&(id, a)| Some((id, i128::from(a).checked_mul(sign2)?)))
                .collect::<Option<Vec<_>>>()?;

            Some((row_scope, rhs2, c2, terms))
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
            explain: &ExplainBoxes<'_>,
            touched: &mut u64,
        ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
            let scaled: Option<Vec<(column::Id, i128)>> = terms
                .iter()
                .map(|&(col, a)| Some((col, i128::from(a).checked_mul(sign)?)))
                .collect();
            let scaled = scaled?;
            match self.explain_inequality_partial(&scaled, rhs, conclusion, explain, touched)? {
                LinearExplain::Pure(lits, scope) => Some((lits, scope)),
                LinearExplain::Partial {
                    remaining_continuous,
                    terms: scaled_terms,
                    rhs,
                    scope: base_scope,
                    ..
                } => {
                    if let [(cont_col, cont_side, _)] = remaining_continuous.as_slice()
                        && let Some((lits, elim_scope)) = self.eliminate_single_continuous(
                            &scaled_terms,
                            rhs,
                            (*cont_col, *cont_side),
                            conclusion,
                            explain,
                            touched,
                        )
                    {
                        return Some((lits, base_scope.join(elim_scope)));
                    }
                    None
                }
            }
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

    use super::explain::ExplainBoxes;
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
            explain: &ExplainBoxes<'_>,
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
                    let Some((extracted, ex_scope)) =
                        self.explain_line_contradiction(&row_line, explain, touched)
                    else {
                        return false;
                    };
                    *scope = scope.join(row_scope).join(ex_scope);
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
                    if let Some((extracted, ex_scope)) =
                        self.explain_line_contradiction(&row_line, explain, touched)
                    {
                        *scope = scope.join(row_scope).join(ex_scope);
                        return self.add_all_integer(extracted, premises);
                    }

                    let cur = read_box(explain.boxes, self.lp.trail(), column);
                    let steer = self.lp.trail().steered(column).steering(cur);
                    // Subcase 1: row forces `column >= cur.1 + 1`, contradicting finite `column <= cur.1`.
                    if !steer.upper
                        && let Some(above) = cur.1.checked_add(1)
                        && let Some((extracted, ex_scope)) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Lower, above),
                            explain,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope).join(ex_scope);
                        premises.insert(literal::Literal::new(column, bound::Side::Upper, cur.1));
                        return self.add_all_integer(extracted, premises);
                    }
                    // Subcase 2: row forces `column <= cur.0 - 1`, contradicting finite `column >= cur.0`.
                    if !steer.lower
                        && let Some(below) = cur.0.checked_sub(1)
                        && let Some((extracted, ex_scope)) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Upper, below),
                            explain,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope).join(ex_scope);
                        premises.insert(literal::Literal::new(column, bound::Side::Lower, cur.0));
                        return self.add_all_integer(extracted, premises);
                    }
                    // Subcase 3: integer rounding on a two-sided row forces `from > to` inside `[cur.0, cur.1]`.
                    if let Some((from, to)) =
                        self.column_bounds_from_line(&row_line, column, explain.boxes, touched)
                        && from > to
                        && let Some(from_minus_1) = from.checked_sub(1)
                        && let Some((p_lo, s_lo)) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Lower, from),
                            explain,
                            touched,
                        )
                        && let Some((p_hi, s_hi)) = self.explain_line_implication(
                            &row_line,
                            literal::Literal::new(column, bound::Side::Upper, from_minus_1),
                            explain,
                            touched,
                        )
                    {
                        *scope = scope.join(row_scope).join(s_lo).join(s_hi);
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
            explain: &ExplainBoxes<'_>,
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
            let Some((extracted, ex_scope)) =
                self.explain_inequality(row.terms(), -1, rhs, None, explain, touched)
            else {
                return false;
            };
            *scope = scope.join(row_scope).join(ex_scope);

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

use std::collections::{BTreeMap, BTreeSet};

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
    pub(crate) const MAX_MIN_STEPS: usize = 64;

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

        // Precompute `(col, side) -> depth` over earlier-depth trail entries (bounded) so Pass 2/3
        // widening and LBD scoring run deterministically without repeated trail scans.
        let mut col_depths: BTreeMap<literal::SideKey, u32> = BTreeMap::new();
        let scan_cap = level_start.min(4_096);
        for t_idx in 0..scan_cap {
            if let Some(entry) = self.lp.trail().entries().get(t_idx) {
                col_depths.insert(
                    literal::SideKey::new(entry.change().column(), entry.change().side()),
                    entry.depth(),
                );
            }
        }

        let mut premises = trail::PremiseSet::new(self.lp.trail(), &before_level);
        let mut scope = literal::Scope::Global;
        let mut resolved_columns: BTreeSet<column::Id> = BTreeSet::new();
        let mut resolved_clauses: BTreeSet<lp_trail::ClauseRef> = BTreeSet::new();
        let seed_explain = explain::ExplainBoxes {
            boxes: &current,
            before_level: Some(&before_level),
            col_depths: Some(&col_depths),
        };

        // Seed initial conflict premises.
        let seeded = match conflict {
            Conflict::Propagation { source, .. } => self.seed_propagation(
                source,
                &seed_explain,
                &mut premises,
                &mut scope,
                &mut touched,
            ),
            Conflict::Clause { id } => {
                resolved_clauses.insert(id);
                self.seed_clause(id, &current, &mut premises, &mut scope, &mut touched)
            }
            Conflict::Row { at } => {
                self.seed_conflict_row(at, &seed_explain, &mut premises, &mut scope, &mut touched)
            }
        };
        if !seeded {
            return Outcome::empty(touched, steps);
        }
        for (key, _) in premises.iter() {
            resolved_columns.insert(key.column);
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

            let step_explain = explain::ExplainBoxes {
                boxes: &current,
                before_level: Some(&before_level),
                col_depths: Some(&col_depths),
            };
            let explained = self.explain_entry(
                item.reason,
                literal::Literal::new(item.column, item.side, req_val),
                &step_explain,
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

            resolved_columns.insert(item.column);
            if let lp_trail::Reason::Clause(cid) = item.reason {
                resolved_clauses.insert(cid);
            }
            premises.remove(item.column, item.side);
            scope = scope.join(reason_scope);
            for lit in new_premises {
                resolved_columns.insert(lit.column());
                premises.insert(lit);
            }
            steps = steps.saturating_add(1);
            if premises.len() > max_premises {
                return Outcome::empty(touched, steps);
            }
        }

        // Bounded recursive 1-UIP clause minimization over earlier-depth Clause/Clique/Implication
        // trail reasons (Sörensson & Biere 2009 / Achterberg 2007).
        if premises.len() > 1 && level_start > 0 && touched < self.max_reads {
            let mut progress = MinProgress {
                scope: &mut scope,
                resolved_clauses: &mut resolved_clauses,
                touched: &mut touched,
            };
            self.minimize_premises(
                &view,
                level_start,
                &before_level,
                &mut premises,
                &mut progress,
            );
        }

        // Convert surviving premises into the negated disjunction.
        if premises.is_empty() {
            return Outcome::empty(touched, steps);
        }
        let mut distinct_depths: BTreeSet<u32> = BTreeSet::new();
        let mut literals = Vec::with_capacity(premises.len());
        for (&key, &val) in premises.iter() {
            if self.lp.analysis().integrality(key.column) != Some(core_column::Integrality::Integer)
            {
                return Outcome::empty(touched, steps);
            }
            let Some(neg) = literal::Literal::new(key.column, key.side, val).negated() else {
                return Outcome::empty(touched, steps);
            };
            resolved_columns.insert(key.column);
            let lit_depth = self.premise_depth(&view, total_len, level_start, key, val);
            if lit_depth > 0 {
                distinct_depths.insert(lit_depth);
            }
            literals.push(neg);
        }
        let Some(normalized) = literal::normalize_disjunction(literals) else {
            return Outcome::empty(touched, steps);
        };
        if normalized.is_empty() || normalized.len() > self.clauses.max_width() {
            return Outcome::empty(touched, steps);
        }
        let lbd = u16::try_from(distinct_depths.len().max(1)).unwrap_or(u16::MAX);

        Outcome {
            clause: Some((normalized, scope)),
            lbd,
            resolved_columns: resolved_columns.into_iter().collect(),
            resolved_clauses: resolved_clauses.into_iter().collect(),
            touched,
            steps,
        }
    }

    fn premise_depth(
        &self,
        view: &trail::CombinedTrail<'_>,
        total_len: usize,
        level_start: usize,
        key: literal::SideKey,
        val: i64,
    ) -> u32 {
        let mut current = trail::read_box(&BTreeMap::new(), self.lp.trail(), key.column);
        for idx in (level_start..total_len).rev() {
            let Some(item) = view.get(idx) else {
                continue;
            };
            if item.column == key.column && item.side == key.side {
                let steered = self.lp.trail().steered(key.column);
                let mut before = current;
                match key.side {
                    bound::Side::Lower => before.0 = item.previous,
                    bound::Side::Upper => before.1 = item.previous,
                }
                if !trail::bound_met(val, key.side, before, steered)
                    && trail::bound_met(val, key.side, current, steered)
                {
                    return item.depth;
                }
                current = before;
            }
        }
        let entries = self.lp.trail().entries();
        let scan_end = level_start.min(entries.len());
        let mut best_depth = 0_u32;
        for entry in entries.iter().take(scan_end) {
            if entry.change().column() == key.column && entry.change().side() == key.side {
                let met = match key.side {
                    bound::Side::Lower => entry.change().value() >= val,
                    bound::Side::Upper => entry.change().value() <= val,
                };
                if met {
                    return entry.depth();
                }
                best_depth = entry.depth();
            }
        }
        best_depth
    }

    fn minimize_premises(
        &self,
        view: &trail::CombinedTrail<'_>,
        level_start: usize,
        before_level: &BTreeMap<column::Id, (i64, i64)>,
        premises: &mut trail::PremiseSet<'_>,
        progress: &mut MinProgress<'_>,
    ) {
        let earlier: Vec<(literal::SideKey, i64)> = premises
            .iter()
            .filter(|(key, val)| {
                let before = trail::read_box(before_level, self.lp.trail(), key.column);
                let steered = self.lp.trail().steered(key.column);
                trail::bound_met(**val, key.side, before, steered)
            })
            .map(|(key, val)| (*key, *val))
            .collect();
        if earlier.is_empty() {
            return;
        }
        let mut memo: BTreeMap<literal::Literal, Option<literal::Scope>> = BTreeMap::new();
        let mut active: BTreeSet<literal::Literal> = BTreeSet::new();
        let mut min_steps = 0_usize;

        for (key, val) in earlier {
            if premises.len() <= 1
                || min_steps >= Self::MAX_MIN_STEPS
                || *progress.touched >= self.max_reads
            {
                break;
            }
            let lit = literal::Literal::new(key.column, key.side, val);
            let mut ctx = MinimizeCtx {
                view,
                level_start,
                before_level,
                premises,
                memo: &mut memo,
                active: &mut active,
                resolved_clauses: progress.resolved_clauses,
                steps: &mut min_steps,
                touched: progress.touched,
            };
            if let Some(min_scope) = self.is_redundant(lit, true, level_start, &mut ctx) {
                memo.insert(lit, Some(min_scope));
                premises.remove(key.column, key.side);
                *progress.scope = progress.scope.join(min_scope);
            }
        }
    }

    fn is_redundant(
        &self,
        lit: literal::Literal,
        is_root: bool,
        max_idx: usize,
        ctx: &mut MinimizeCtx<'_, '_>,
    ) -> Option<literal::Scope> {
        let base_box = self.lp.trail().base().get(lit.column().slot()).copied()?;
        let steered = self.lp.trail().steered(lit.column());
        if !is_root {
            if trail::bound_met(lit.value(), lit.side(), base_box, steered) {
                return Some(literal::Scope::Global);
            }
            if let Some(req) = ctx.premises.get(lit.column(), lit.side()) {
                let implied = match lit.side() {
                    bound::Side::Lower => req >= lit.value(),
                    bound::Side::Upper => req <= lit.value(),
                };
                if implied {
                    return Some(literal::Scope::Global);
                }
            }
            if let Some(cached) = ctx.memo.get(&lit) {
                return *cached;
            }
        }
        if *ctx.steps >= Self::MAX_MIN_STEPS
            || *ctx.touched >= self.max_reads
            || !ctx.active.insert(lit)
        {
            return None;
        }

        let found_entry = self.find_establishing_entry(ctx.view, max_idx, lit, ctx.touched);
        let result = found_entry.and_then(|(e_idx, item)| match item.reason {
            lp_trail::Reason::Clause(cid) => {
                *ctx.steps = ctx.steps.saturating_add(1);
                let cl = self.clauses.get(cid)?;
                let mut matched = false;
                let mut reqs = Vec::with_capacity(cl.literals().len().saturating_sub(1));
                for &cl_lit in cl.literals() {
                    let implies = cl_lit.column() == lit.column()
                        && cl_lit.side() == lit.side()
                        && match lit.side() {
                            bound::Side::Lower => cl_lit.value() >= lit.value(),
                            bound::Side::Upper => cl_lit.value() <= lit.value(),
                        };
                    if !matched && implies {
                        matched = true;
                        continue;
                    }
                    let req = cl_lit.negated()?;
                    if self.lp.analysis().integrality(req.column())
                        != Some(core_column::Integrality::Integer)
                    {
                        return None;
                    }
                    reqs.push(req);
                }
                if !matched {
                    return None;
                }
                let mut combined = cl.scope();
                for req in reqs {
                    let sub_scope = self.is_redundant(req, false, e_idx, ctx)?;
                    combined = combined.join(sub_scope);
                }
                ctx.resolved_clauses.insert(cid);
                Some(combined)
            }
            lp_trail::Reason::Clique(_) | lp_trail::Reason::Implication(_) => {
                if ctx.level_start.saturating_sub(e_idx) > 512 {
                    return None;
                }
                *ctx.steps = ctx.steps.saturating_add(1);
                let mut boxes = ctx.before_level.clone();
                for back in (item.start..ctx.level_start).rev() {
                    *ctx.touched = ctx.touched.saturating_add(1);
                    if *ctx.touched >= self.max_reads {
                        return None;
                    }
                    if let Some(earlier) = ctx.view.get(back) {
                        trail::set_box(
                            &mut boxes,
                            self.lp.trail(),
                            earlier.column,
                            earlier.side,
                            earlier.previous,
                        );
                    }
                }
                let explain = explain::ExplainBoxes {
                    boxes: &boxes,
                    before_level: None,
                    col_depths: None,
                };
                let (reqs, reason_scope) =
                    self.explain_entry(item.reason, lit, &explain, ctx.touched)?;
                let mut combined = reason_scope;
                for req in reqs {
                    if self.lp.analysis().integrality(req.column())
                        != Some(core_column::Integrality::Integer)
                    {
                        return None;
                    }
                    let sub_scope = self.is_redundant(req, false, item.start, ctx)?;
                    combined = combined.join(sub_scope);
                }
                Some(combined)
            }
            _ => None,
        });

        ctx.active.remove(&lit);
        ctx.memo.insert(lit, result);
        result
    }

    fn find_establishing_entry(
        &self,
        view: &trail::CombinedTrail<'_>,
        max_idx: usize,
        lit: literal::Literal,
        touched: &mut u64,
    ) -> Option<(usize, trail::TrailItem)> {
        let mut cur = trail::read_box(&BTreeMap::new(), self.lp.trail(), lit.column());
        let steered = self.lp.trail().steered(lit.column());
        let total = view.len();
        for idx in (0..total).rev() {
            *touched = touched.saturating_add(1);
            if *touched >= self.max_reads {
                return None;
            }
            let item = view.get(idx)?;
            if item.column == lit.column() && item.side == lit.side() {
                let after = cur;
                match item.side {
                    bound::Side::Lower => cur.0 = item.previous,
                    bound::Side::Upper => cur.1 = item.previous,
                }
                if idx < max_idx
                    && !trail::bound_met(lit.value(), lit.side(), cur, steered)
                    && trail::bound_met(lit.value(), lit.side(), after, steered)
                {
                    return Some((idx, item));
                }
            }
        }
        None
    }

    fn explain_entry(
        &self,
        entry_reason: lp_trail::Reason,
        conclusion: literal::Literal,
        explain: &explain::ExplainBoxes<'_>,
        touched: &mut u64,
    ) -> Option<(Vec<literal::Literal>, literal::Scope)> {
        let analysis = self.lp.analysis();
        match entry_reason {
            lp_trail::Reason::Model(row_id) => {
                let row_line = analysis.problem_line(row_id)?;
                let row_scope = self.line_scope(&row_line)?;
                let (premises, ex_scope) =
                    self.explain_line_implication(&row_line, conclusion, explain, touched)?;
                Some((premises, row_scope.join(ex_scope)))
            }
            lp_trail::Reason::Pool(cut::RowRef::Conflict(at)) => {
                let (row, validity) = self.pool.conflict_row(at)?;
                let row_scope = self.validity_scope(validity, lp_trail::RangeSource::Model)?;
                let rhs = i128::from(row.lower()).checked_neg()?;
                let (premises, ex_scope) = self.explain_inequality(
                    row.terms(),
                    -1,
                    rhs,
                    Some(conclusion),
                    explain,
                    touched,
                )?;
                Some((premises, row_scope.join(ex_scope)))
            }
            lp_trail::Reason::Pool(row_ref) => {
                let engine_row = self.lp.row(row_ref)?;
                let id = self.lp.current(engine_row).ok()?;
                let row_line = analysis.line(id)?;
                let row_scope = self.line_scope(&row_line)?;
                let (premises, ex_scope) =
                    self.explain_line_implication(&row_line, conclusion, explain, touched)?;
                Some((premises, row_scope.join(ex_scope)))
            }
            lp_trail::Reason::Appended(id) => {
                let row_line = analysis.line(id)?;
                let row_scope = self.line_scope(&row_line)?;
                let (premises, ex_scope) =
                    self.explain_line_implication(&row_line, conclusion, explain, touched)?;
                Some((premises, row_scope.join(ex_scope)))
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
                    let cur = trail::read_box(explain.boxes, self.lp.trail(), lit.column());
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
                    if let Some((premises, ex_scope)) =
                        self.explain_line_implication(&row_line, conclusion, explain, touched)
                    {
                        return Some((premises, exp_scope.join(row_scope).join(ex_scope)));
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

struct MinProgress<'b> {
    scope: &'b mut literal::Scope,
    resolved_clauses: &'b mut BTreeSet<lp_trail::ClauseRef>,
    touched: &'b mut u64,
}

struct MinimizeCtx<'a, 'b> {
    view: &'a trail::CombinedTrail<'a>,
    level_start: usize,
    before_level: &'a BTreeMap<column::Id, (i64, i64)>,
    premises: &'a trail::PremiseSet<'a>,
    memo: &'b mut BTreeMap<literal::Literal, Option<literal::Scope>>,
    active: &'b mut BTreeSet<literal::Literal>,
    resolved_clauses: &'b mut BTreeSet<lp_trail::ClauseRef>,
    steps: &'b mut usize,
    touched: &'b mut u64,
}

// Result of one first-UIP resolution attempt, with deterministic work counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) clause: Option<(Vec<literal::Literal>, literal::Scope)>,
    pub(crate) lbd: u16,
    pub(crate) resolved_columns: Vec<column::Id>,
    pub(crate) resolved_clauses: Vec<lp_trail::ClauseRef>,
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
            lbd: 1,
            resolved_columns: Vec::new(),
            resolved_clauses: Vec::new(),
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

    // 1-UIP minimization test:
    //   x0, x1, x2, x3 in {0, 1}
    //   Stored clause c0: (x0 <= 0 OR x2 >= 1)
    //   Stored clause c1: (x0 <= 0 OR x1 <= 0 OR x3 >= 1)
    //   Conflict row r0: x1 + x2 + x3 <= 2
    //   Depth 1: branch x0 >= 1, unit-prop c0 => x2 >= 1.
    //   Depth 2: branch x1 >= 1, unit-prop c1 => x3 >= 1.
    //   Resolution gives unminimized 1-UIP `(x0 <= 0 OR x1 <= 0 OR x2 <= 0)`.
    //   Recursive 1-UIP minimization sees `x2 >= 1` is implied by `x0 >= 1` via `c0`,
    //   so it eliminates `x2 <= 0` and produces the strictly stronger clause `(x0 <= 0 OR x1 <= 0)`.
    //   Every assignment satisfying {c0, c1, r0} satisfies `(x0 <= 0 OR x1 <= 0)`.
    #[test]
    fn minimize_1uip_strictly_subsumes_and_remains_sound() {
        let (mut node_lp, cols, rows) = build_lp(
            &[(0, 1, core_column::Integrality::Integer); 4],
            &[(vec![(1, 1), (2, 1), (3, 1)], row::Range::AtMost(2))],
        );
        let (x0, x1, x2, x3) = (at(&cols, 0), at(&cols, 1), at(&cols, 2), at(&cols, 3));
        let r0_id = node_lp.formulation().ids().row(at(&rows, 0)).unwrap();
        let cut_pool = pool::CutPool::new();
        let st = store::Store::default();
        let mut clauses = clause::ClauseStore::default();
        let empty = BTreeSet::new();
        let (c0_ref, _) = clauses.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x2, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty,
        );
        let (c1_ref, _) = clauses.insert(
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Upper, 0),
                literal::Literal::new(x3, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &empty,
        );

        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 1)],
                trail::Reason::Branch,
                1,
            )
            .unwrap();
        node_lp
            .tighten(
                &[change::Change::new(x2, bound::Side::Lower, 1)],
                trail::Reason::Clause(c0_ref.expect("c0 kept")),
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
                &[change::Change::new(x3, bound::Side::Lower, 1)],
                trail::Reason::Clause(c1_ref.expect("c1 kept")),
                2,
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
            2,
        );
        let (learned, scope) = out.clause.expect("expected minimized 1-UIP clause");
        assert_eq!(scope, literal::Scope::Global);
        assert_eq!(
            learned,
            vec![
                literal::Literal::new(x0, bound::Side::Upper, 0),
                literal::Literal::new(x1, bound::Side::Upper, 0),
            ]
        );
        // Oracle check across all 16 {0, 1}^4 assignments: every assignment satisfying c0, c1, r0
        // satisfies the learned minimized clause and any assignment falsifying the minimized clause
        // also falsifies the unminimized (x0 <= 0 OR x1 <= 0 OR x2 <= 0) on feasible (c0) points.
        for mask in 0_u8..16 {
            let v = [
                i64::from(mask & 1),
                i64::from((mask >> 1) & 1),
                i64::from((mask >> 2) & 1),
                i64::from((mask >> 3) & 1),
            ];
            let sat_c0 = at(&v, 0) <= 0 || at(&v, 2) >= 1;
            let sat_c1 = at(&v, 0) <= 0 || at(&v, 1) <= 0 || at(&v, 3) >= 1;
            let sat_r0 = at(&v, 1) + at(&v, 2) + at(&v, 3) <= 2;
            let sat_learned = at(&v, 0) <= 0 || at(&v, 1) <= 0;
            if sat_c0 && sat_c1 && sat_r0 {
                assert!(sat_learned, "minimized clause cut feasible mask {mask}");
            }
        }
    }

    // Continuous partial-relaxation and single-step Fourier-Motzkin fallback test:
    // Part A: x0 in [0, 10] int, y in [0, 10] cont, r0: 2*x0 + y <= 10.
    //   y >= 2 (tightened) and x0 >= 6 -> even relaxing y back to 0 leaves 2*6 = 12 > 10,
    //   so partial continuous relaxation succeeds and yields valid pure-integer `x0 <= 5`.
    // Part B: x0, x1 in {0, 1} int, y in [0, 10] cont.
    //   r0: -3*x0 + y >= 0  (so x0 >= 1 => y >= 3 by propagation)
    //   r1: 2*x1 + y <= 4   (so x1 >= 1, y >= 3 => 5 > 4!)
    //   y cannot relax to base 0 at x1 = 1 (2*1 + 0 = 2 <= 4), so single-step FM combines r0 + r1
    //   into `3*x0 + 2*x1 <= 4`, yielding exact pure-integer clause `x0 <= 0 OR x1 <= 0`!
    #[test]
    fn explain_inequality_partial_continuous_fallback_sound() {
        // Part A: tightened continuous relaxes back to base when slack exceeds gap.
        let (mut lp_a, cols_a, rows_a) = build_lp(
            &[
                (0, 10, core_column::Integrality::Integer),
                (0, 10, core_column::Integrality::Continuous),
            ],
            &[(vec![(0, 2), (1, 1)], row::Range::AtMost(10))],
        );
        let (x0_a, y_a) = (at(&cols_a, 0), at(&cols_a, 1));
        let r0_a = lp_a.formulation().ids().row(at(&rows_a, 0)).unwrap();
        let cut_pool = pool::CutPool::new();
        let st = store::Store::default();
        let clauses = clause::ClauseStore::default();

        lp_a.tighten(
            &[
                change::Change::new(y_a, bound::Side::Lower, 2),
                change::Change::new(x0_a, bound::Side::Lower, 6),
            ],
            trail::Reason::Branch,
            1,
        )
        .unwrap();
        let out_a =
            resolve::Resolver::new(&lp_a, &cut_pool, &st, &clauses, level::Id::new(0), 65_536)
                .resolve(
                    resolve::Conflict::Propagation {
                        source: propagation::Emptied::Line {
                            line: propagation::Line::Row(r0_a),
                            pass: 0,
                        },
                        log: &[],
                    },
                    1,
                );
        assert_eq!(
            out_a.clause,
            Some((
                vec![literal::Literal::new(x0_a, bound::Side::Upper, 5)],
                literal::Scope::Global,
            ))
        );

        // Part B: 1-step exact continuous elimination recovers pure-integer conflict clause.
        let (mut lp_b, cols_b, rows_b) = build_lp(
            &[
                (0, 1, core_column::Integrality::Integer),
                (0, 1, core_column::Integrality::Integer),
                (0, 10, core_column::Integrality::Continuous),
            ],
            &[
                (vec![(0, -3), (2, 1)], row::Range::AtLeast(0)),
                (vec![(1, 2), (2, 1)], row::Range::AtMost(4)),
            ],
        );
        let (x0_b, x1_b, y_b) = (at(&cols_b, 0), at(&cols_b, 1), at(&cols_b, 2));
        let r0_b = lp_b.formulation().ids().row(at(&rows_b, 0)).unwrap();
        let r1_b = lp_b.formulation().ids().row(at(&rows_b, 1)).unwrap();

        lp_b.tighten(
            &[change::Change::new(x0_b, bound::Side::Lower, 1)],
            trail::Reason::Branch,
            1,
        )
        .unwrap();
        let derived_y = propagation::Derived::new(
            y_b,
            bound::Side::Lower,
            3,
            0,
            propagation::Line::Row(r0_b),
            0,
            0,
        );
        lp_b.tighten(
            &[change::Change::new(y_b, bound::Side::Lower, 3)],
            trail::Reason::Model(at(&rows_b, 0)),
            1,
        )
        .unwrap();
        lp_b.tighten(
            &[change::Change::new(x1_b, bound::Side::Lower, 1)],
            trail::Reason::Branch,
            2,
        )
        .unwrap();

        let out_b =
            resolve::Resolver::new(&lp_b, &cut_pool, &st, &clauses, level::Id::new(0), 65_536)
                .resolve(
                    resolve::Conflict::Propagation {
                        source: propagation::Emptied::Line {
                            line: propagation::Line::Row(r1_b),
                            pass: 1,
                        },
                        log: &[derived_y],
                    },
                    2,
                );
        let (learned_b, scope_b) = out_b
            .clause
            .expect("single-continuous FM elimination should learn binary clause");
        assert_eq!(scope_b, literal::Scope::Global);
        assert_eq!(
            learned_b,
            vec![
                literal::Literal::new(x0_b, bound::Side::Upper, 0),
                literal::Literal::new(x1_b, bound::Side::Upper, 0),
            ]
        );
    }
}
