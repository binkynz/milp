//! Exact primal presolve passes for activity tightening, row clean-up, empty columns, implied-integer detection, row GCD scaling, and gate detection.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

pub(crate) mod coefficient {
    //! Exact coefficient tightening on unit-span integer variables using global activity.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Reverse;
    use std::collections::BTreeMap;

    use milp_simplex::column as engine_column;

    use crate::model::{column, row};
    use crate::presolve::protected::guard;
    use crate::presolve::working::probe as working_probe;
    use crate::presolve::working::row::span;
    use crate::presolve::working::strengthen;
    use crate::presolve::{budget, clique, record, transaction, view};

    // Exact unit-span (`upper - lower == 1`) integer coefficient tightening on strictly one-sided
    // (`AtMost` or `AtLeast`) live `Guard::Open` rows with finite relevant activity. Candidate rows
    // are prioritized by highest tightenable potential and positive slack, and candidates inside
    // each row are processed in descending `|a_j|` order, combining global activity slack,
    // clique-partitioned bounds, and probing implications.
    pub(crate) struct Coefficient;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum SlackSign {
        ZeroOrNegative,
        Positive,
    }

    struct CoeffRowCandidate {
        slot: u32,
        sense: record::Side,
        row_span: span::Span,
        fixed_sum: i128,
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
        candidates: Vec<(u128, u32, usize)>,
        max_global_delta: u128,
        positive_slack: SlackSign,
        max_abs_a: u128,
        row_len: usize,
    }

    impl Coefficient {
        pub(crate) fn run(
            view: &view::Primal<'_>,
            rows: &[u32],
            cliques: &clique::CliqueTable,
            implications: &clique::ImplicationGraph,
        ) -> (Vec<transaction::Transaction>, u64) {
            const MAX_CLIQUE_ROW_TERMS: usize = 128;
            const MAX_CLIQUE_CHECKS_PER_ROW: usize = 16;
            const MAX_PROBE_CHECKS_PER_ROW: usize = 4;

            let nonzeros = view.nonzeros();
            let mut scan_ctrl =
                budget::YieldController::new(budget::PassKind::CoefficientStrengthen, nonzeros);
            let mut clique_ctrl =
                budget::YieldController::new(budget::PassKind::CoefficientStrengthen, nonzeros);
            let mut probe_ctrl = budget::YieldController::with_spec(
                budget::PassKind::CoefficientStrengthen,
                nonzeros,
                budget::EffortSpec {
                    min_floor: 4_096,
                    nnz_multiplier: 1,
                    hard_multiplier: 2,
                    min_samples: 8,
                    min_yield_milli: 3,
                },
            );
            let mut transactions = Vec::new();
            let mut scanned = 0_u64;
            let col_view = view.column_view();
            let probe_matrix = view.probe_matrix();

            let mut ordered_slots: Vec<(usize, u32)> = rows
                .iter()
                .filter_map(|&slot| {
                    let listed = view.row(slot)?;
                    if listed.guard() != guard::Guard::Open {
                        return None;
                    }
                    match (listed.lower(), listed.upper()) {
                        (None, Some(_)) | (Some(_), None) => Some((listed.terms().len(), slot)),
                        _ => None,
                    }
                })
                .collect();
            ordered_slots.sort_unstable();

            let mut row_queue: Vec<CoeffRowCandidate> = Vec::new();
            for &(_, slot) in &ordered_slots {
                if !scan_ctrl.status().allows_more() {
                    break;
                }
                let Some(listed) = view.row(slot) else {
                    continue;
                };
                if listed.guard() != guard::Guard::Open {
                    continue;
                }
                let sense = match (listed.lower(), listed.upper()) {
                    (None, Some(_)) => record::Side::Upper,
                    (Some(_), None) => record::Side::Lower,
                    _ => continue,
                };
                let read = listed.entries();
                scanned = scanned.saturating_add(read);
                scan_ctrl.record_item(read.max(1));
                let Some(row_span) = span::Span::over(listed.terms(), view.boxes(), view.opens())
                else {
                    continue;
                };
                let relevant_open = match sense {
                    record::Side::Upper => row_span.open().1,
                    record::Side::Lower => row_span.open().0,
                };
                if relevant_open != 0 {
                    continue;
                }
                let Some(fixed_sum) =
                    strengthen::RowMath::fixed_sum(listed.terms(), view.boxes(), view.opens())
                else {
                    continue;
                };
                let mut candidates: Vec<(u128, u32, usize)> = listed
                    .terms()
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, &(col_slot, a))| {
                        let col_idx = usize::try_from(col_slot).ok()?;
                        if a.unsigned_abs() <= 1
                            || !strengthen::RowMath::is_unit_span_integer(
                                col_idx,
                                view.boxes(),
                                view.opens(),
                                view.integrality_slice(),
                            )
                        {
                            return None;
                        }
                        Some((i128::from(a).unsigned_abs(), col_slot, pos))
                    })
                    .collect();
                if candidates.is_empty() {
                    continue;
                }
                // Guard against duplicate column slots in a single row.
                let mut all_cols: Vec<u32> = listed.terms().iter().map(|&(c, _)| c).collect();
                all_cols.sort_unstable();
                if all_cols
                    .windows(2)
                    .any(|pair| matches!(pair, [a, b] if a == b))
                {
                    continue;
                }
                scan_ctrl.record_yield(budget::ReductionYield::Coefficient, 1);
                candidates.sort_unstable_by_key(|&(abs_a, col_slot, _)| (Reverse(abs_a), col_slot));

                let mut max_global_delta = 0_u128;
                let mut max_abs_a = 0_u128;
                for &(abs_a, col_slot, pos) in &candidates {
                    max_abs_a = max_abs_a.max(abs_a);
                    if let Some(&(_, a)) = listed.terms().get(pos) {
                        let _ = col_slot;
                        let delta_opt = match sense {
                            record::Side::Upper => listed.upper().and_then(|u| {
                                strengthen::RowMath::max_delta_at_most(row_span.most(), u, a)
                            }),
                            record::Side::Lower => listed.lower().and_then(|l| {
                                strengthen::RowMath::max_delta_at_least(row_span.least(), l, a)
                            }),
                        };
                        if let Some(d) = delta_opt
                            && let Ok(du) = u128::try_from(d)
                        {
                            max_global_delta = max_global_delta.max(du);
                        }
                    }
                }
                let positive_slack = match sense {
                    record::Side::Upper => {
                        match listed.upper().is_some_and(|u| row_span.most() > u) {
                            true => SlackSign::Positive,
                            false => SlackSign::ZeroOrNegative,
                        }
                    }
                    record::Side::Lower => {
                        match listed.lower().is_some_and(|l| row_span.least() < l) {
                            true => SlackSign::Positive,
                            false => SlackSign::ZeroOrNegative,
                        }
                    }
                };
                row_queue.push(CoeffRowCandidate {
                    slot,
                    sense,
                    row_span,
                    fixed_sum,
                    terms: listed.terms().to_vec(),
                    lower: listed.lower(),
                    upper: listed.upper(),
                    candidates,
                    max_global_delta,
                    positive_slack,
                    max_abs_a,
                    row_len: listed.terms().len(),
                });
            }
            row_queue.sort_unstable_by_key(|item| {
                (
                    Reverse(item.max_global_delta),
                    Reverse(item.positive_slack),
                    Reverse(item.max_abs_a),
                    item.row_len,
                    item.slot,
                )
            });

            for item in row_queue {
                let slot = item.slot;
                let sense = item.sense;
                let row_span = item.row_span;
                let fixed_sum = item.fixed_sum;
                let candidates = item.candidates;
                let id = row::Id::new(slot);
                let mut cur_terms = item.terms;
                let mut cur_lower = item.lower;
                let mut cur_upper = item.upper;
                let mut most = row_span.most();
                let mut least = row_span.least();
                let mut changes = Vec::new();
                let mut probe_checks = 0_usize;
                let mut clique_checks = 0_usize;
                let row_clique_eligible = !cliques.cliques().is_empty()
                    && cur_terms.len() <= MAX_CLIQUE_ROW_TERMS
                    && clique_ctrl.status().allows_more()
                    && cur_terms.iter().any(|&(c, _)| cliques.has_column(c));
                let mut base_clique_bounds: Option<clique::CliqueBounds> = if row_clique_eligible
                    && cliques.truncation() == clique::Truncation::Complete
                {
                    let work = u64::try_from(cur_terms.len()).unwrap_or(0);
                    scanned = scanned.saturating_add(work);
                    clique_ctrl.charge_work(work);
                    Some(cliques.row_clique_bounds(&cur_terms, col_view, None))
                } else {
                    None
                };

                for &(_, col_slot, pos) in &candidates {
                    let Some(&(_, mut a)) = cur_terms.get(pos) else {
                        continue;
                    };
                    if a.unsigned_abs() <= 1 {
                        continue;
                    }
                    let Ok(col_idx) = usize::try_from(col_slot) else {
                        continue;
                    };
                    let Some(col_lower) = view.boxes().get(col_idx).map(|b| b.lower()) else {
                        continue;
                    };
                    let col_id = column::Id::new(col_slot);

                    // 1. Global activity tightening.
                    let global_m = match sense {
                        record::Side::Upper => {
                            strengthen::RowMath::global_slack_bound_at_most(most, a)
                        }
                        record::Side::Lower => {
                            strengthen::RowMath::global_slack_bound_at_least(least, a)
                        }
                    };
                    if let Some(m_slack) = global_m
                        && let Some(delta) = match sense {
                            record::Side::Upper => cur_upper.and_then(|u| {
                                strengthen::RowMath::max_delta_from_slack_at_most(m_slack, u, a)
                            }),
                            record::Side::Lower => cur_lower.and_then(|l| {
                                strengthen::RowMath::max_delta_from_slack_at_least(m_slack, l, a)
                            }),
                        }
                        && let Some(step) = strengthen::RowMath::step_unit_span_tighten(
                            (cur_lower, cur_upper),
                            (most, least),
                            fixed_sum,
                            col_lower,
                            a,
                            delta,
                            m_slack,
                        )
                    {
                        if let Some(entry) = cur_terms.get_mut(pos) {
                            entry.1 = step.new_a;
                        }
                        a = step.new_a;
                        cur_lower = step.next_lower;
                        cur_upper = step.next_upper;
                        most = step.next_most;
                        least = step.next_least;
                        base_clique_bounds = None;
                        changes.push(transaction::Change::TightenCoefficient {
                            row: id,
                            column: col_id,
                            delta,
                        });
                    }

                    if a.unsigned_abs() <= 1 {
                        continue;
                    }
                    let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                        &cur_terms, cur_lower, cur_upper, col_view, col_slot,
                    ) else {
                        continue;
                    };

                    // 2. Clique-aware tightening (single witness row or multi-clique partition).
                    if row_clique_eligible && clique_ctrl.status().allows_more() {
                        let col_in_clique = cliques.has_column(col_slot);
                        if !col_in_clique
                            && base_clique_bounds.is_none()
                            && cliques.truncation() == clique::Truncation::Complete
                        {
                            let work = u64::try_from(cur_terms.len()).unwrap_or(0);
                            scanned = scanned.saturating_add(work);
                            clique_ctrl.charge_work(work);
                            base_clique_bounds =
                                Some(cliques.row_clique_bounds(&cur_terms, col_view, None));
                        }
                        let clique_res = if col_in_clique {
                            if clique_checks < MAX_CLIQUE_CHECKS_PER_ROW {
                                clique_checks = clique_checks.saturating_add(1);
                                let work = u64::try_from(cur_terms.len()).unwrap_or(0);
                                scanned = scanned.saturating_add(work);
                                clique_ctrl.record_item(work.max(1));
                                Some(cliques.row_clique_bounds(
                                    &cur_terms,
                                    col_view,
                                    Some((col_slot, slack_val)),
                                ))
                            } else {
                                None
                            }
                        } else if let Some(clique::CliqueBounds::Bounded {
                            least: b_lo,
                            most: b_hi,
                            ..
                        }) = base_clique_bounds
                        {
                            let derived_m = match sense {
                                record::Side::Upper => b_hi.and_then(|hi| {
                                    strengthen::RowMath::global_slack_bound_at_most(hi, a)
                                }),
                                record::Side::Lower => b_lo.and_then(|lo| {
                                    strengthen::RowMath::global_slack_bound_at_least(lo, a)
                                }),
                            };
                            derived_m.map(|m| clique::CliqueBounds::Bounded {
                                least: (sense == record::Side::Lower).then_some(m),
                                most: (sense == record::Side::Upper).then_some(m),
                                least_witness: clique::CliqueWitness::Multiple,
                                most_witness: clique::CliqueWitness::Multiple,
                            })
                        } else {
                            None
                        };
                        if let Some(clique::CliqueBounds::Bounded {
                            least: c_least,
                            most: c_most,
                            least_witness,
                            most_witness,
                        }) = clique_res
                        {
                            let (m_opt, witness_kind) = match sense {
                                record::Side::Upper => (c_most, most_witness),
                                record::Side::Lower => (c_least, least_witness),
                            };
                            if let Some(m_clique) = m_opt {
                                let witness = match witness_kind {
                                    clique::CliqueWitness::None => None,
                                    clique::CliqueWitness::Single(w) if w != id => Some(Some(w)),
                                    clique::CliqueWitness::Single(_)
                                    | clique::CliqueWitness::Multiple
                                        if cliques.truncation() == clique::Truncation::Complete =>
                                    {
                                        Some(None)
                                    }
                                    clique::CliqueWitness::Single(_)
                                    | clique::CliqueWitness::Multiple => None,
                                };
                                if let Some(witness) = witness {
                                    let verified_m = match witness {
                                        Some(w_id) => view.row(w_id.get()).and_then(|w_row| {
                                            let bounds = clique::CliqueTable::single_clique_bounds(
                                                &cur_terms,
                                                col_view,
                                                (col_slot, slack_val),
                                                clique::RowSlice {
                                                    terms: w_row.terms(),
                                                    lower: w_row.lower(),
                                                    upper: w_row.upper(),
                                                },
                                            )?;
                                            match sense {
                                                record::Side::Upper => bounds.1,
                                                record::Side::Lower => bounds.0,
                                            }
                                        }),
                                        None => Some(m_clique),
                                    };
                                    if let Some(m_slack) = verified_m
                                        && let Some(delta) = match sense {
                                            record::Side::Upper => cur_upper.and_then(|u| {
                                                strengthen::RowMath::max_delta_from_slack_at_most(
                                                    m_slack, u, a,
                                                )
                                            }),
                                            record::Side::Lower => cur_lower.and_then(|l| {
                                                strengthen::RowMath::max_delta_from_slack_at_least(
                                                    m_slack, l, a,
                                                )
                                            }),
                                        }
                                        && let Some(step) =
                                            strengthen::RowMath::step_unit_span_tighten(
                                                (cur_lower, cur_upper),
                                                (most, least),
                                                fixed_sum,
                                                col_lower,
                                                a,
                                                delta,
                                                m_slack,
                                            )
                                    {
                                        if let Some(entry) = cur_terms.get_mut(pos) {
                                            entry.1 = step.new_a;
                                        }
                                        a = step.new_a;
                                        cur_lower = step.next_lower;
                                        cur_upper = step.next_upper;
                                        most = step.next_most;
                                        least = step.next_least;
                                        base_clique_bounds = None;
                                        if witness.is_none() {
                                            let rebuild_est = u64::from(view.rows_len());
                                            scanned = scanned.saturating_add(rebuild_est);
                                            clique_ctrl.charge_work(rebuild_est);
                                        }
                                        clique_ctrl
                                            .record_yield(budget::ReductionYield::Coefficient, 1);
                                        changes.push(
                                            transaction::Change::CliqueCoefficientTighten {
                                                row: id,
                                                column: col_id,
                                                delta,
                                                witness,
                                            },
                                        );
                                    }
                                }
                            }
                        }
                    }

                    if a.unsigned_abs() <= 1
                        || probe_checks >= MAX_PROBE_CHECKS_PER_ROW
                        || !probe_ctrl.status().allows_more()
                        || implications.is_empty()
                    {
                        continue;
                    }
                    // 3. Implication / probing-aware tightening on unit-span `[l, l + 1]` columns.
                    if strengthen::RowMath::is_unit_span_integer(
                        col_idx,
                        view.boxes(),
                        view.opens(),
                        view.integrality_slice(),
                    ) && let Some(pol) = clique::unit_polarity(col_view, col_slot, slack_val)
                        && let Some(lit) = clique::Literal::new(col_slot, pol)
                    {
                        let candidate_probes =
                            collect_candidate_probes(implications, lit, col_slot, &cur_terms, view);
                        for probe_col in candidate_probes {
                            if probe_checks >= MAX_PROBE_CHECKS_PER_ROW
                                || !probe_ctrl.status().allows_more()
                            {
                                break;
                            }
                            probe_checks = probe_checks.saturating_add(1);
                            let (probed_bound, probe_entries) =
                                working_probe::ProbeMath::probed_row_bound(
                                    &probe_matrix,
                                    col_view,
                                    &cur_terms,
                                    (col_slot, slack_val),
                                    (probe_col, sense),
                                    working_probe::Limits::Enforced,
                                    None,
                                );
                            scanned = scanned.saturating_add(probe_entries);
                            probe_ctrl.record_item(probe_entries.max(1));
                            let working_probe::ProbedRowBound::Bounded(m_slack) = probed_bound
                            else {
                                continue;
                            };
                            let Some(delta) = (match sense {
                                record::Side::Upper => cur_upper.and_then(|u| {
                                    strengthen::RowMath::max_delta_from_slack_at_most(m_slack, u, a)
                                }),
                                record::Side::Lower => cur_lower.and_then(|l| {
                                    strengthen::RowMath::max_delta_from_slack_at_least(
                                        m_slack, l, a,
                                    )
                                }),
                            }) else {
                                continue;
                            };
                            let Some(step) = strengthen::RowMath::step_unit_span_tighten(
                                (cur_lower, cur_upper),
                                (most, least),
                                fixed_sum,
                                col_lower,
                                a,
                                delta,
                                m_slack,
                            ) else {
                                continue;
                            };
                            if let Some(entry) = cur_terms.get_mut(pos) {
                                entry.1 = step.new_a;
                            }
                            cur_lower = step.next_lower;
                            cur_upper = step.next_upper;
                            most = step.next_most;
                            least = step.next_least;
                            base_clique_bounds = None;
                            probe_ctrl.record_yield(budget::ReductionYield::Coefficient, 1);
                            changes.push(transaction::Change::ProbedCoefficientTighten {
                                row: id,
                                column: col_id,
                                delta,
                                probe: column::Id::new(probe_col),
                            });
                            break;
                        }
                    }
                }

                if !changes.is_empty() {
                    transactions.push(transaction::Transaction::new(
                        vec![transaction::Condition::Live(id)],
                        changes,
                        0,
                    ));
                }
            }

            (transactions, scanned)
        }
    }

    fn collect_candidate_probes(
        implications: &clique::ImplicationGraph,
        lit: clique::Literal,
        col_slot: u32,
        cur_terms: &[(u32, i64)],
        view: &view::Primal<'_>,
    ) -> Vec<u32> {
        let sorted = cur_terms
            .windows(2)
            .all(|pair| matches!(pair, [a, b] if a.0 <= b.0));
        let in_row = |c: u32| {
            c != col_slot
                && if sorted {
                    cur_terms.binary_search_by_key(&c, |&(s, _)| s).is_ok()
                } else {
                    cur_terms.iter().any(|&(s, _)| s == c)
                }
        };
        let mut hits: BTreeMap<u32, usize> = BTreeMap::new();
        let mut record_witness = |witness: clique::Witness| {
            let p = match witness {
                clique::Witness::Row(_) => col_slot,
                clique::Witness::Probed(id) => id.get(),
            };
            if let Ok(p_idx) = usize::try_from(p)
                && !view.substituted(p)
                && strengthen::RowMath::is_unit_span_integer(
                    p_idx,
                    view.boxes(),
                    view.opens(),
                    view.integrality_slice(),
                )
            {
                let count = hits.entry(p).or_insert(0);
                *count = count.saturating_add(1);
            }
        };

        for &(to_lit, witness) in implications.edges_of(lit) {
            if in_row(to_lit.column()) {
                record_witness(witness);
            }
        }
        for ib in implications.bounds_of(lit) {
            if in_row(ib.column) {
                record_witness(ib.witness);
            }
        }

        let mut ranked: Vec<(Reverse<usize>, u32)> = hits
            .into_iter()
            .map(|(p, count)| (Reverse(count), p))
            .collect();
        ranked.sort_unstable();
        ranked.truncate(2);

        ranked.into_iter().map(|(_, p)| p).collect()
    }

    #[expect(dead_code, reason = "helper used by tests or internal checks")]
    fn side_fits(value: i128) -> bool {
        i64::try_from(value)
            .is_ok_and(|side| side.unsigned_abs() <= engine_column::Bounds::LIMIT.unsigned_abs())
    }
}
pub(crate) mod dominated {
    //! Dominated column removal.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - Gerald Gamrath, Thorsten Koch, Alexander Martin, Matthias Miltenberger, Dieter Weninger (2015). Progress in presolving for mixed integer programming. Mathematical Programming Computation 7(4):367-398.

    use std::collections::BTreeMap;

    use crate::control::{job, tally};
    use crate::model::column;
    use crate::presolve::pass::gate;
    use crate::presolve::protected::guard;
    use crate::presolve::transaction;
    use crate::presolve::view::{bearing, ranked};

    // A column held at its lower bound because another, its dominator, serves wherever it does:
    // moving the column's whole amount above its bound onto the dominator, one for one, keeps every
    // row (no row stopped from rising gains, none stopped from falling loses), costs no more in any
    // objective, and fits the dominator's box, because a row both are in already bounds their sum by
    // it. So from any point a point with the column at its bound is reached that meets every row and
    // every hold and is no worse at any level; it ranks no later in the tie order when the move's
    // first change among the tie coordinates is a gain, and where the dominator is strictly cheaper
    // in an objective that decides, no best point holds the column off its bound at all. A row that
    // only one of the two is in stops the move, unless it is the dominator's own gate row and the
    // column sits behind the same gate, which is then open wherever the column is above 0. Columns
    // an indicator record or a hold's support names are never read as either. Only columns of one
    // key are compared: behind the same gates, in the same binding rows of two sides with the same
    // coefficient, and in the same binding rows of one side that a gain of theirs breaks, a level's
    // or a hold's rows aside. The second is needed of any dominator; the first and the third leave
    // out one behind fewer gates, or in fewer such rows, than the column, which keeps the pairs within
    // each key rather than within each row.
    // Applied one at a time, each against a dominator still open, so two columns equal in everything
    // never both go.
    pub(crate) struct Dominated;

    impl Dominated {
        // One transaction per dominated column, in column order, with the entries read and the
        // pairs of columns compared; comparing stops at the limit, which only leaves columns in.
        // Under a limit each column's gate and key reading, each row's winners and each comparison
        // step the pace, and a stop ends the pass at once with no transaction, its reading so far.
        pub(crate) fn run(
            view: &ranked::Ranked<'_>,
            limit: u64,
            pace: &mut job::Pace,
        ) -> (Vec<transaction::Transaction>, u64, u64) {
            let width = usize::try_from(view.columns()).unwrap_or(0);
            let mut read = 0_u64;
            let mut compared = 0_u64;
            let mut gates: Vec<Vec<gate::Gate>> = Vec::with_capacity(width);
            for slot in 0..view.columns() {
                let (found, entries) = match view.candidate(slot) {
                    true => gate::Gate::of(view, slot),
                    false => (Vec::new(), 0),
                };
                read = read.saturating_add(entries);
                gates.push(found);
                if pace.step(tally::Tally::read(entries), entries.max(1)) != job::Verdict::Go {
                    return (Vec::new(), read, compared);
                }
            }
            // What a dominator must share with the column, as a key: its gates, since a dominator's
            // gate rows must sit on gates the column is behind too, and its binding rows of two
            // sides with its coefficient there, since any change in such a row breaks it. Only
            // columns of one key are compared, which keeps the pairs within each key rather than
            // within each row.
            let mut keys: Vec<Vec<(u8, u32, i64)>> = Vec::with_capacity(width);
            let mut keyed = 0_u64;
            for (slot, listed) in (0..view.columns()).zip(&gates) {
                let (key, entries) = match view.candidate(slot) {
                    true => (
                        Dominated::key(view, slot, listed),
                        u64::try_from(view.rows_of(slot).len()).unwrap_or(u64::MAX),
                    ),
                    false => (Vec::new(), 0),
                };
                keys.push(key);
                keyed = keyed.saturating_add(entries);
                if pace.step(tally::Tally::read(entries), entries.max(1)) != job::Verdict::Go {
                    return (Vec::new(), read.saturating_add(keyed), compared);
                }
            }
            read = read.saturating_add(keyed);
            let key_of = |column: u32| {
                usize::try_from(column)
                    .ok()
                    .and_then(|slot| keys.get(slot))
                    .map_or(&[][..], Vec::as_slice)
            };
            let mut winners: Vec<Option<Vec<(u32, i64)>>> = Vec::new();
            let mut gone = vec![false; width];
            let mut found = Vec::new();
            'columns: for loser in 0..view.columns() {
                let Some(held) = view.bounds(loser) else {
                    continue;
                };
                let ranked_at_bound = view
                    .ties(loser)
                    .iter()
                    .all(|(_, scale)| held.lower() == 0 || *scale == 0);
                if !(view.candidate(loser) && ranked_at_bound) {
                    continue;
                }
                for (row, a) in view.rows_of(loser) {
                    let slot = usize::try_from(*row).unwrap_or(usize::MAX);
                    if winners.len() <= slot {
                        winners.resize(slot.saturating_add(1), None);
                    }
                    let Some(cached) = winners.get_mut(slot) else {
                        continue;
                    };
                    let mut listing = None;
                    let listed = cached.get_or_insert_with(|| {
                        let (mut listed, entries) = Dominated::winners(view, *row);
                        listed.sort_by(|(one, _), (other, _)| {
                            key_of(*one).cmp(key_of(*other)).then(one.cmp(other))
                        });
                        read = read.saturating_add(entries);
                        listing = Some(entries);
                        listed
                    });
                    if let Some(entries) = listing
                        && pace.step(tally::Tally::read(entries), entries.max(1))
                            != job::Verdict::Go
                    {
                        return (Vec::new(), read, compared);
                    }
                    let own = key_of(loser);
                    let from = listed.partition_point(|(winner, _)| key_of(*winner) < own);
                    let to = listed.partition_point(|(winner, _)| key_of(*winner) <= own);
                    for (winner, b) in listed.get(from..to).unwrap_or_default() {
                        if compared >= limit {
                            break 'columns;
                        }
                        let fits = *winner != loser
                            && (*a > 0) == (*b > 0)
                            && b.unsigned_abs() <= a.unsigned_abs()
                            && usize::try_from(*winner)
                                .ok()
                                .and_then(|slot| gone.get(slot))
                                .is_some_and(|gone| !gone);
                        if !fits {
                            read = read.saturating_add(1);
                            if pace.step(tally::Tally::read(1), 1) != job::Verdict::Go {
                                return (Vec::new(), read, compared);
                            }
                            continue;
                        }
                        let (dominates, entries) =
                            Dominated::dominates(view, &gates, *winner, loser);
                        read = read.saturating_add(entries);
                        compared = compared.saturating_add(1);
                        let step = tally::Tally::read(entries).add(tally::Tally::scan(1));
                        if pace.step(step, entries.max(1)) != job::Verdict::Go {
                            return (Vec::new(), read, compared);
                        }
                        if dominates {
                            if let Some(mark) =
                                usize::try_from(loser).ok().and_then(|s| gone.get_mut(s))
                            {
                                *mark = true;
                            }
                            found.push(transaction::Transaction::new(
                                Vec::new(),
                                vec![transaction::Change::Dominate {
                                    column: column::Id::new(loser),
                                    value: held.lower(),
                                }],
                                0,
                            ));
                            continue 'columns;
                        }
                    }
                }
            }

            (found, read, compared)
        }

        // The column's gates, its binding rows of two sides with its coefficient, and the other
        // binding rows a hold never lowers where a gain of the column breaks the row, in order.
        fn key(
            view: &ranked::Ranked<'_>,
            column: u32,
            gates: &[gate::Gate],
        ) -> Vec<(u8, u32, i64)> {
            let mut key: Vec<(u8, u32, i64)> = gates
                .iter()
                .map(|gate| (0, gate.gate, 0))
                .chain(view.rows_of(column).iter().filter_map(|(row, a)| {
                    let bearing = view.bearing_of(*row)?;
                    let binding = bearing.force == bearing::Force::Binding;
                    let both = bearing.rising.is_some() && bearing.falling.is_some();
                    let kept = view
                        .row(*row)
                        .is_none_or(|listed| listed.guard() == guard::Guard::Kept);
                    let own = gates.iter().any(|gate| gate.row == *row);
                    match (binding, both, kept, own) {
                        (true, true, _, _) => Some((1, *row, *a)),
                        (true, false, false, false) if bearing.rising.is_some() && *a > 0 => {
                            Some((2, *row, 0))
                        }
                        (true, false, false, false) if bearing.falling.is_some() && *a < 0 => {
                            Some((2, *row, 0))
                        }
                        _ => None,
                    }
                }))
                .collect();
            key.sort_unstable();
            key.dedup();

            key
        }

        // The columns of a binding row whose upper bound the row itself implies, each with its
        // coefficient: the candidates with a positive coefficient where the row is stopped from
        // rising and the room above its least activity fits their box, and with a negative one where
        // it is stopped from falling, likewise. Only these can take another column's amount in the
        // row without leaving their box.
        fn winners(view: &ranked::Ranked<'_>, row: u32) -> (Vec<(u32, i64)>, u64) {
            let (Some(listed), Some(bearing)) = (view.row(row), view.bearing_of(row)) else {
                return (Vec::new(), 1);
            };
            if bearing.force == bearing::Force::Slack {
                return (Vec::new(), 1);
            }
            let found = listed
                .terms()
                .iter()
                .filter(|(slot, a)| {
                    let room = match *a > 0 {
                        true => bearing.rising,
                        false => bearing.falling,
                    };
                    let (Some(room), Some(held)) = (room, view.bounds(*slot)) else {
                        return false;
                    };
                    let width = i128::from(held.upper()) - i128::from(held.lower());

                    *a != 0
                        && view.candidate(*slot)
                        && room >= 0
                        && room / i128::from(a.unsigned_abs()) <= width
                })
                .copied()
                .collect();

            (found, listed.entries())
        }

        // Whether the winner dominates the loser, given that a row both are in fits the loser's
        // amount into the winner's box, with the entries read.
        fn dominates(
            view: &ranked::Ranked<'_>,
            gates: &[Vec<gate::Gate>],
            winner: u32,
            loser: u32,
        ) -> (bool, u64) {
            let mut read = 1_u64;
            let mut strictly = false;
            let (ours, theirs) = (view.costs(winner), view.costs(loser));
            let (mut left, mut right) = (0_usize, 0_usize);
            while let Some((objective, c_winner, c_loser)) =
                Dominated::next(ours, theirs, &mut left, &mut right)
            {
                read = read.saturating_add(1);
                if c_winner > c_loser {
                    return (false, read);
                }
                strictly |= c_winner < c_loser && view.decides(objective);
            }
            if !strictly {
                // The move's change at each tie coordinate, per unit moved: the first that is not
                // zero must be a gain.
                let mut moved: BTreeMap<u32, i128> = BTreeMap::new();
                for (coordinate, scale) in view.ties(winner) {
                    *moved.entry(*coordinate).or_default() += i128::from(*scale);
                }
                for (coordinate, scale) in view.ties(loser) {
                    *moved.entry(*coordinate).or_default() -= i128::from(*scale);
                }
                read = read.saturating_add(u64::try_from(moved.len()).unwrap_or(u64::MAX));
                if moved
                    .values()
                    .find(|change| **change != 0)
                    .is_some_and(|first| *first < 0)
                {
                    return (false, read);
                }
            }
            let gate_of = |column: u32| {
                usize::try_from(column)
                    .ok()
                    .and_then(|slot| gates.get(slot))
                    .map_or(&[][..], Vec::as_slice)
            };
            let (ours, theirs) = (view.rows_of(winner), view.rows_of(loser));
            let (mut left, mut right) = (0_usize, 0_usize);
            while let Some((row, a_winner, a_loser)) =
                Dominated::next(ours, theirs, &mut left, &mut right)
            {
                read = read.saturating_add(1);
                let Some(bearing) = view.bearing_of(row) else {
                    continue;
                };
                if bearing.force == bearing::Force::Slack {
                    continue;
                }
                let change = i128::from(a_winner) - i128::from(a_loser);
                let breaks = (bearing.rising.is_some() && change > 0)
                    || (bearing.falling.is_some() && change < 0);
                if !breaks {
                    continue;
                }
                let behind = a_loser == 0
                    && gate_of(winner)
                        .iter()
                        .find(|gate| gate.row == row)
                        .is_some_and(|own| gate_of(loser).iter().any(|gate| gate.gate == own.gate));
                if !behind {
                    return (false, read);
                }
            }

            (true, read)
        }

        // The next key of two lists sorted by key, with each list's value there, 0 where it has
        // none. A key a list repeats is given once per repeat.
        fn next(
            ours: &[(u32, i64)],
            theirs: &[(u32, i64)],
            left: &mut usize,
            right: &mut usize,
        ) -> Option<(u32, i64, i64)> {
            match (ours.get(*left), theirs.get(*right)) {
                (None, None) => None,
                (Some((key, value)), None) => {
                    *left += 1;
                    Some((*key, *value, 0))
                }
                (None, Some((key, value))) => {
                    *right += 1;
                    Some((*key, 0, *value))
                }
                (Some((one, a)), Some((other, b))) => match one.cmp(other) {
                    std::cmp::Ordering::Less => {
                        *left += 1;
                        Some((*one, *a, 0))
                    }
                    std::cmp::Ordering::Greater => {
                        *right += 1;
                        Some((*other, 0, *b))
                    }
                    std::cmp::Ordering::Equal => {
                        *left += 1;
                        *right += 1;
                        Some((*one, *a, *b))
                    }
                },
            }
        }
    }
}
pub(crate) mod dual_fix {
    //! Dual fixing by variable locks.
    //!
    //! # References
    //!
    //! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use milp_simplex::column as engine_column;

    use crate::control::{job, tally};
    use crate::model::column;
    use crate::presolve::transaction;
    use crate::presolve::view::ranked;
    use crate::presolve::working::row::{locks, open};

    // Exact multi-level lock-based dual fixing over the ranked view.
    //
    // Every objective in `MipProblem` is minimized and a larger tie-coordinate sum ranks first. A
    // boxed, non-`Kept`, single-occurrence column `x_j ∈ [l_j, u_j]` (`l_j < u_j`) may be fixed to:
    // - `l_j` when `down_locks == 0` across every live row (`Guard::Open` non-slack, `Guard::Kept`
    //   with an implicit upper side, and `Guard::Aside`), `c[obj, j] >= 0` in every objective, and
    //   either some deciding objective (`Rule::Exact` or `Position::Last`) has `c[obj, j] > 0` or the
    //   column's first nonzero aggregated tie scale is `<= 0`;
    // - `u_j` under the exact mirror: `up_locks == 0`, `c[obj, j] <= 0` in every objective, and either
    //   some deciding objective has `c[obj, j] < 0` or the first nonzero aggregated tie scale is `>= 0`.
    //
    // When both directions hold simultaneously (zero locks both ways, zero cost in every objective,
    // and zero net tie scale at every coordinate), the column fixes to `0.clamp(l_j, u_j)`. Because
    // locks are monotone under fixing and objective/tie contributions are additive, all qualifying
    // columns in a round may be committed together without invalidating one another.
    pub(crate) struct DualFix;

    impl DualFix {
        // One transaction per dual-fixable column in canonical column order, with entries read and
        // candidate columns checked. Stops when `checked` reaches `limit` or `pace` stops.
        pub(crate) fn run(
            view: &ranked::Ranked<'_>,
            limit: u64,
            pace: &mut job::Pace,
        ) -> (Vec<transaction::Transaction>, u64, u64) {
            let mut read = 0_u64;
            let mut checked = 0_u64;
            let mut found = Vec::new();
            for slot in 0..view.columns() {
                if !view.dual_candidate(slot) {
                    continue;
                }
                if checked >= limit {
                    return (Vec::new(), read, checked);
                }
                let Some(held) = view.bounds(slot) else {
                    continue;
                };
                let (column_locks, row_entries) = view.locks(slot);
                let cost_entries = u64::try_from(view.costs(slot).len()).unwrap_or(u64::MAX);
                let tie_entries = u64::try_from(view.ties(slot).len()).unwrap_or(u64::MAX);
                let entries = row_entries
                    .saturating_add(cost_entries)
                    .saturating_add(tie_entries)
                    .max(1);
                read = read.saturating_add(entries);
                checked = checked.saturating_add(1);
                let step = tally::Tally::read(entries).add(tally::Tally::scan(1));
                if pace.step(step, entries) != job::Verdict::Go {
                    return (Vec::new(), read, checked);
                }
                if let Some(value) =
                    DualFix::target(view, slot, column_locks, held, view.open(slot))
                {
                    found.push(transaction::Transaction::new(
                        Vec::new(),
                        vec![transaction::Change::DualFix {
                            column: column::Id::new(slot),
                            value,
                        }],
                        0,
                    ));
                }
            }

            (found, read, checked)
        }

        // Exact bound to fix `column` to, or `None` when locks, multi-level costs, or the tie order
        // prevent fixing in either direction (supports one-sided free columns when the target
        // bound is finite).
        fn target(
            view: &ranked::Ranked<'_>,
            column: u32,
            column_locks: locks::Locks,
            held: engine_column::Bounds,
            free: open::Open,
        ) -> Option<i64> {
            let free_down = column_locks.down() == 0;
            let free_up = column_locks.up() == 0;
            if !free_down && !free_up {
                return None;
            }
            let mut all_nonneg = true;
            let mut all_nonpos = true;
            let mut decides_pos = false;
            let mut decides_neg = false;
            for &(objective, c) in view.costs(column) {
                if c < 0 {
                    all_nonneg = false;
                    if view.decides(objective) {
                        decides_neg = true;
                    }
                } else if c > 0 {
                    all_nonpos = false;
                    if view.decides(objective) {
                        decides_pos = true;
                    }
                }
            }
            let need_lower_tie = !free.lower && free_down && all_nonneg && !decides_pos;
            let need_upper_tie = !free.upper && free_up && all_nonpos && !decides_neg;
            let first_tie = match need_lower_tie || need_upper_tie {
                true => DualFix::first_tie_sign(view.ties(column)),
                false => Ordering::Equal,
            };
            let can_lower = !free.lower
                && free_down
                && all_nonneg
                && (decides_pos || first_tie != Ordering::Greater);
            let can_upper = !free.upper
                && free_up
                && all_nonpos
                && (decides_neg || first_tie != Ordering::Less);

            match (can_lower, can_upper) {
                (true, true) => Some(0_i64.clamp(held.lower(), held.upper())),
                (true, false) => Some(held.lower()),
                (false, true) => Some(held.upper()),
                (false, false) => None,
            }
        }

        // Sign of the column's net tie scale at its lowest coordinate with a nonzero sum.
        fn first_tie_sign(ties: &[(u32, i64)]) -> Ordering {
            if ties.is_empty() {
                return Ordering::Equal;
            }
            let mut summed: BTreeMap<u32, i128> = BTreeMap::new();
            for &(coordinate, scale) in ties {
                *summed.entry(coordinate).or_default() += i128::from(scale);
            }

            summed
                .values()
                .find(|&&total| total != 0)
                .map_or(Ordering::Equal, |&total| total.cmp(&0))
        }
    }
}
pub(crate) mod parallel {
    //! Parallel column merging.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.

    use std::collections::BTreeMap;

    use milp_simplex::{coefficient, column as engine_column};

    use crate::control::{job, tally};
    use crate::model::{column, row};
    use crate::presolve::pass::gate;
    use crate::presolve::transaction;
    use crate::presolve::view::ranked;

    // Integer columns with lower bound 0 that are equal in every standing row and in every
    // objective, merged into the first of them, whose box becomes the sum of theirs: any split of
    // one total over them gives every row and level the same value. A column's own gate rows count
    // as equal when the gates are, and are added into one row (`gate::Gate`). The tie order decides
    // which may merge: columns with no entry; columns whose one entry shares a coordinate and a
    // scale, since the amount there is then the total's; and columns of one positive scale, each alone
    // on its coordinate, whose coordinates no column still open names anything between: filling the
    // lowest coordinate first is then the tie order's own best split, and a larger total ranks
    // first exactly when the split amounts do. Nothing merges across any other arrangement.
    pub(crate) struct Parallel;

    // A column's rows, gates, costs and kind of tie entry, equal exactly when two columns may merge
    // as far as rows and costs go.
    type Signature = Vec<(u8, u32, i64)>;

    impl Parallel {
        const ROW: u8 = 0;
        const GATE: u8 = 1;
        const COST: u8 = 2;
        const TIE: u8 = 3;

        // One transaction per run, in order of the run's first column, with the entries read and the
        // columns signed; nothing once signing would pass the limit. Under a limit each signature
        // steps the pace, and a stop ends the pass at once with no transaction, its reading so far.
        pub(crate) fn run(
            view: &ranked::Ranked<'_>,
            limit: u64,
            pace: &mut job::Pace,
        ) -> (Vec<transaction::Transaction>, u64, u64) {
            let mut read = 0_u64;
            let mut signed_columns = 0_u64;
            let mut signed: Vec<(Signature, u32, Vec<gate::Gate>)> = Vec::new();
            for slot in 0..view.columns() {
                if signed_columns >= limit {
                    return (Vec::new(), read, signed_columns);
                }
                let Some((signature, gates, entries)) = Parallel::signature(view, slot) else {
                    continue;
                };
                read = read.saturating_add(entries);
                signed_columns = signed_columns.saturating_add(1);
                signed.push((signature, slot, gates));
                let step = tally::Tally::read(entries).add(tally::Tally::scan(1));
                if pace.step(step, entries) != job::Verdict::Go {
                    return (Vec::new(), read, signed_columns);
                }
            }
            signed.sort_by(|(one, a, _), (other, b, _)| one.cmp(other).then(a.cmp(b)));
            let placed = Parallel::placed(view);
            let mut runs: Vec<Vec<u32>> = signed
                .chunk_by(|(one, _, _), (other, _, _)| one == other)
                .filter(|class| class.len() > 1)
                .flat_map(|class| {
                    let columns: Vec<u32> = class.iter().map(|(_, slot, _)| *slot).collect();
                    Parallel::runs(view, &columns, &placed)
                })
                .collect();
            runs.sort();
            let gates: BTreeMap<u32, &[gate::Gate]> = signed
                .iter()
                .map(|(_, slot, gates)| (*slot, gates.as_slice()))
                .collect();
            let found = runs
                .iter()
                .filter_map(|run| Parallel::merged(view, run, &gates))
                .collect();

            (found, read, signed_columns)
        }

        // A candidate's signature and gate rows, with the entries read; none for a column no merge
        // may take.
        fn signature(
            view: &ranked::Ranked<'_>,
            slot: u32,
        ) -> Option<(Signature, Vec<gate::Gate>, u64)> {
            let ties = view.ties(slot);
            let fits = view.candidate(slot)
                && view.bounds(slot).is_some_and(|held| held.lower() == 0)
                && ties.len() <= 1;
            if !fits {
                return None;
            }
            let (mut gates, read) = gate::Gate::of(view, slot);
            gates.sort_by_key(|listed| listed.gate);
            // Two gate rows on one gate could not be paired with another column's.
            if gates.windows(2).any(|pair| match pair {
                [one, other] => one.gate == other.gate,
                _ => false,
            }) {
                return None;
            }
            let mut signature: Signature = view
                .rows_of(slot)
                .iter()
                .filter(|(listed, _)| view.row(*listed).is_some())
                .map(
                    |(listed, a)| match gates.iter().find(|gate| gate.row == *listed) {
                        Some(gate) => (Parallel::GATE, gate.gate, *a),
                        None => (Parallel::ROW, *listed, *a),
                    },
                )
                .chain(
                    view.costs(slot)
                        .iter()
                        .map(|(objective, c)| (Parallel::COST, *objective, *c)),
                )
                .chain(ties.iter().map(|(_, scale)| (Parallel::TIE, 0, *scale)))
                .collect();
            signature.sort_unstable();
            let entries = read
                .saturating_add(u64::try_from(signature.len()).unwrap_or(u64::MAX))
                .max(1);

            Some((signature, gates, entries))
        }

        // Per coordinate some entry names: how many of its entries are on a column not held at 0, and
        // whether a column still open names it.
        fn placed(view: &ranked::Ranked<'_>) -> BTreeMap<u32, (u32, bool)> {
            let mut placed: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
            for slot in 0..view.columns() {
                let Some(held) = view.bounds(slot) else {
                    continue;
                };
                let zero = held.lower() == 0 && held.upper() == 0;
                let open = held.lower() < held.upper();
                for (coordinate, _) in view.ties(slot) {
                    let entry = placed.entry(*coordinate).or_insert((0, false));
                    entry.0 = entry.0.saturating_add(u32::from(!zero));
                    entry.1 |= open;
                }
            }

            placed
        }

        // The runs within one class of equal columns, each in the order the way back fills it.
        fn runs(
            view: &ranked::Ranked<'_>,
            columns: &[u32],
            placed: &BTreeMap<u32, (u32, bool)>,
        ) -> Vec<Vec<u32>> {
            let mut at: Vec<(u32, i64, u32)> = columns
                .iter()
                .filter_map(|slot| {
                    let (coordinate, scale) = view.ties(*slot).first()?;
                    Some((*coordinate, *scale, *slot))
                })
                .collect();
            if at.is_empty() {
                return vec![columns.to_vec()];
            }
            at.sort_unstable();
            let shared: Vec<Vec<u32>> = at
                .chunk_by(|(one, _, _), (other, _, _)| one == other)
                .filter(|group| group.len() > 1)
                .map(|group| group.iter().map(|(_, _, slot)| *slot).collect())
                .collect();
            // The coordinates an open column names, in order: two are next to each other when no
            // other lies between them here.
            let opened: Vec<u32> = placed
                .iter()
                .filter(|(_, (_, open))| *open)
                .map(|(coordinate, _)| *coordinate)
                .collect();
            let lone: Vec<(usize, u32)> = at
                .chunk_by(|(one, _, _), (other, _, _)| one == other)
                .filter_map(|group| match group {
                    [(coordinate, scale, slot)] => {
                        let alone = placed.get(coordinate).is_some_and(|(named, _)| *named == 1);
                        let position = opened.binary_search(coordinate).ok()?;
                        (alone && *scale > 0).then_some((position, *slot))
                    }
                    _ => None,
                })
                .collect();
            let across = lone
                .chunk_by(|(left, _), (right, _)| left.saturating_add(1) == *right)
                .filter(|run| run.len() > 1)
                .map(|run| run.iter().map(|(_, slot)| *slot).collect());

            shared.into_iter().chain(across).collect()
        }

        // The run's transaction: every column after the first merged into it, and each of their gate
        // rows joined into the first's row on that gate. None when a summed box, gate coefficient or
        // side would leave its type.
        fn merged(
            view: &ranked::Ranked<'_>,
            run: &[u32],
            gates: &BTreeMap<u32, &[gate::Gate]>,
        ) -> Option<transaction::Transaction> {
            let (first, rest) = run.split_first()?;
            let total = run.iter().try_fold(0_i64, |total, slot| {
                total.checked_add(view.bounds(*slot)?.upper())
            })?;
            engine_column::Bounds::new(0, total).ok()?;
            let own = gates.get(first).copied().unwrap_or_default();
            for listed in own {
                let coefficient = run.iter().try_fold(0_i64, |sum, slot| {
                    let held = gates
                        .get(slot)?
                        .iter()
                        .find(|gate| gate.gate == listed.gate)?;
                    sum.checked_add(held.m)
                })?;
                if coefficient == 0
                    || coefficient.unsigned_abs() > coefficient::Coefficient::LIMIT.unsigned_abs()
                {
                    return None;
                }
                let gate_bounds = view.bounds(listed.gate)?;
                let side = i128::from(coefficient).checked_mul(i128::from(gate_bounds.lower()))?;
                let side = i64::try_from(side).ok()?;
                if side.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs() {
                    return None;
                }
                let act_min =
                    i128::from(coefficient).checked_mul(i128::from(gate_bounds.upper()))?;
                if act_min.unsigned_abs() > i128::from(engine_column::Bounds::LIMIT).unsigned_abs()
                {
                    return None;
                }
            }
            let mut changes = Vec::new();
            for slot in rest {
                changes.push(transaction::Change::Merge {
                    column: column::Id::new(*slot),
                    into: column::Id::new(*first),
                });
                for listed in gates.get(slot).copied().unwrap_or_default() {
                    let into = own.iter().find(|gate| gate.gate == listed.gate)?;
                    changes.push(transaction::Change::Join {
                        row: row::Id::new(listed.row),
                        into: row::Id::new(into.row),
                        gate: column::Id::new(listed.gate),
                    });
                }
            }

            Some(transaction::Transaction::new(Vec::new(), changes, 0))
        }
    }
}
pub(crate) mod parallel_row {
    //! Exact parallel row detection, merging, and infeasibility detection.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    use crate::control::{job, tally};
    use crate::model::row;
    use crate::presolve::protected::guard;
    use crate::presolve::working::canonical;
    use crate::presolve::{budget, outcome, transaction, view};

    // Groups live `Guard::Open` rows with at least two live terms by their primitive positive-leading
    // canonical coefficient vector (using a deterministic `BTreeMap`). Within each parallel group,
    // either proves exact infeasibility when the tightened lower bound strictly exceeds the upper
    // bound, or merges redundant rows pairwise into the lowest-indexed survivor row. Under a work
    // limit, each scanned row and merge check steps `pace`, aborting immediately on a stop verdict.
    pub(crate) struct ParallelRow;

    impl ParallelRow {
        pub(crate) fn run(
            view: &view::Primal<'_>,
            pace: &mut job::Pace,
        ) -> (Vec<transaction::Transaction>, u64, job::Verdict) {
            ParallelRow::run_within_spec(
                view,
                view.nonzeros(),
                budget::PassKind::ColumnStage.default_spec(),
                pace,
            )
        }

        pub(crate) fn run_within_spec(
            view: &view::Primal<'_>,
            nonzeros: u64,
            spec: budget::EffortSpec,
            pace: &mut job::Pace,
        ) -> (Vec<transaction::Transaction>, u64, job::Verdict) {
            let mut ctrl =
                budget::YieldController::with_spec(budget::PassKind::ColumnStage, nonzeros, spec);
            let mut ordered_slots: Vec<(usize, u32)> = (0..view.rows_len())
                .filter_map(|slot| {
                    let listed = view.row(slot)?;
                    (listed.guard() == guard::Guard::Open).then_some((listed.terms().len(), slot))
                })
                .collect();
            ordered_slots.sort_unstable();
            let mut groups: BTreeMap<Vec<(u32, i128)>, Vec<Grouped>> = BTreeMap::new();
            let mut scanned = 0_u64;
            for (_, slot) in ordered_slots {
                if !ctrl.status().allows_more() {
                    break;
                }
                let Some(listed) = view.row(slot) else {
                    continue;
                };
                if listed.guard() != guard::Guard::Open {
                    continue;
                }
                let entries = listed.entries();
                scanned = scanned.saturating_add(entries);
                ctrl.record_item(entries.max(1));
                let status = pace.step(tally::Tally::read(entries), entries.max(1));
                if status != job::Verdict::Go {
                    return (Vec::new(), scanned, status);
                }
                let Some(canon) = canonical::Canonical::canonicalize(
                    listed.terms(),
                    listed.lower(),
                    listed.upper(),
                    view.boxes(),
                    view.opens(),
                    view.integrality_slice(),
                ) else {
                    continue;
                };
                let Some((lo, hi)) = canon.bounds() else {
                    continue;
                };
                let entry = groups.entry(canon.key).or_default();
                if !entry.is_empty() {
                    ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                }
                entry.push(Grouped {
                    row: row::Id::new(slot),
                    scale: canon.scale,
                    lo,
                    hi,
                    all_integer: canon.all_integer,
                });
            }

            let mut transactions = Vec::new();
            for (_, mut group) in groups {
                if group.len() < 2 {
                    continue;
                }
                group.sort_unstable_by_key(|item| item.row.get());
                let mut best_lo: Option<((i128, u128), row::Id, u128, bool)> = None;
                let mut best_hi: Option<((i128, u128), row::Id, u128, bool)> = None;
                for item in &group {
                    if let Some(lo) = item.lo
                        && best_lo.is_none_or(|(prev, _, _, _)| {
                            canonical::Canonical::cmp_ratio(lo, prev) == Ordering::Greater
                        })
                    {
                        best_lo = Some((lo, item.row, item.scale, item.all_integer));
                    }
                    if let Some(hi) = item.hi
                        && best_hi.is_none_or(|(prev, _, _, _)| {
                            canonical::Canonical::cmp_ratio(hi, prev) == Ordering::Less
                        })
                    {
                        best_hi = Some((hi, item.row, item.scale, item.all_integer));
                    }
                }
                if let (Some((lo, r_lo, scale_lo, all_int)), Some((hi, r_hi, _, _))) =
                    (best_lo, best_hi)
                    && canonical::Canonical::cmp_ratio(lo, hi) == Ordering::Greater
                {
                    let proof = if r_lo == r_hi && all_int {
                        match u64::try_from(scale_lo) {
                            Ok(divisor) if divisor > 1 => {
                                outcome::Contradiction::RowDivisor { row: r_lo, divisor }
                            }
                            _ => continue,
                        }
                    } else if r_lo != r_hi {
                        outcome::Contradiction::ParallelRows {
                            first: r_lo,
                            second: r_hi,
                        }
                    } else {
                        continue;
                    };
                    let conditions = match r_lo == r_hi {
                        true => vec![transaction::Condition::Live(r_lo)],
                        false => vec![
                            transaction::Condition::Live(r_lo),
                            transaction::Condition::Live(r_hi),
                        ],
                    };
                    transactions.push(transaction::Transaction::new(
                        conditions,
                        vec![transaction::Change::Infeasible(proof)],
                        0,
                    ));
                    continue;
                }

                let Some(first) = group.first() else {
                    continue;
                };
                let survivor = first.row;
                let Some(mut cur_row) = view
                    .row(survivor.get())
                    .map(|listed| (listed.terms().to_vec(), listed.lower(), listed.upper()))
                else {
                    continue;
                };
                let mut conditions = vec![transaction::Condition::Live(survivor)];
                let mut changes = Vec::new();
                for item in group.iter().skip(1) {
                    let Some(other) = view.row(item.row.get()) else {
                        continue;
                    };
                    let merge_entries = u64::try_from(cur_row.0.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(other.entries());
                    scanned = scanned.saturating_add(merge_entries);
                    let status = pace.step(tally::Tally::read(merge_entries), merge_entries.max(1));
                    if status != job::Verdict::Go {
                        return (Vec::new(), scanned, status);
                    }
                    match canonical::Canonical::merge_rows(
                        (&cur_row.0, cur_row.1, cur_row.2),
                        (other.terms(), other.lower(), other.upper()),
                        view.boxes(),
                        view.opens(),
                        view.integrality_slice(),
                    ) {
                        canonical::MergeResult::Merged {
                            terms,
                            lower,
                            upper,
                        } => {
                            cur_row = (terms, lower, upper);
                            conditions.push(transaction::Condition::Live(item.row));
                            changes.push(transaction::Change::MergeRow {
                                row: item.row,
                                into: survivor,
                            });
                        }
                        canonical::MergeResult::Infeasible => {
                            conditions.push(transaction::Condition::Live(item.row));
                            changes.push(transaction::Change::Infeasible(
                                outcome::Contradiction::ParallelRows {
                                    first: survivor,
                                    second: item.row,
                                },
                            ));
                            break;
                        }
                        canonical::MergeResult::Invalid => {}
                    }
                }
                if !changes.is_empty() {
                    transactions.push(transaction::Transaction::new(conditions, changes, 0));
                }
            }
            // Sort transactions deterministically by their first condition's row id.
            transactions.sort_unstable_by_key(|tx| {
                tx.conditions().first().map_or(u32::MAX, |cond| match cond {
                    transaction::Condition::Live(id) => id.get(),
                    transaction::Condition::Empty(id) => id.get(),
                })
            });

            (transactions, scanned, job::Verdict::Go)
        }
    }

    struct Grouped {
        row: row::Id,
        scale: u128,
        lo: Option<(i128, u128)>,
        hi: Option<(i128, u128)>,
        all_integer: bool,
    }
}
pub(crate) mod probe {
    //! Binary probing by speculative exact activity propagation.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Reverse;
    use std::collections::BTreeMap;

    use crate::control::{job, tally};
    use crate::model::column;
    use crate::presolve::pass::{activity, clean};
    use crate::presolve::protected::guard;
    use crate::presolve::working::probe;
    use crate::presolve::working::row::{liveness, open};
    use crate::presolve::{self, budget, clique, outcome, record, transaction, view, working};

    // Exact, deterministic binary probing pass over unfixed `[0, 1]` integer columns appearing in at
    // least two live non-`Aside` rows. Speculatively propagates `b = 0` and `b = 1` over a sparse
    // zero-clone overlay with 1-step clique propagation and adaptive yield-scaled budgeting,
    // committing single-side refutations as `Fixing::Probed`, two-sided refutations as exact
    // replay-verifiable `Contradiction`s, two-sided common bound tightenings as
    // `Record::ProbedTightened`, and opposite-branch binary fixings as `Record::ProbedSubstituted`,
    // while feeding single-branch implications into `ImplicationGraph` for SCC compression.
    pub(crate) struct Probe;

    // Result of running the probing pass on `working`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum ProbeResult {
        Done {
            narrowed: Vec<u32>,
            learned_cols: Vec<u32>,
            int_yield: probe::IntProbeYield,
        },
        Stopped,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CandidateFlow {
        Stopped,
        Completed(probe::IntProbeYield),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BinaryEqPresence {
        Absent,
        Present,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum UnitEligibility {
        Ineligible,
        Eligible,
    }

    impl Probe {
        #[cfg(test)]
        pub(crate) fn run(
            working: &mut working::Working,
            nonzeros: u64,
            limit: u64,
            (cliques, implications): (&clique::CliqueTable, &mut clique::ImplicationGraph),
            pace: &mut job::Pace,
        ) -> Result<ProbeResult, outcome::Contradiction> {
            Probe::run_with_policy(
                working,
                nonzeros,
                limit,
                (cliques, implications),
                probe::IntProbePolicy::Run,
                pace,
            )
        }

        #[cfg(test)]
        pub(crate) fn run_with_policy(
            working: &mut working::Working,
            nonzeros: u64,
            limit: u64,
            (cliques, implications): (&clique::CliqueTable, &mut clique::ImplicationGraph),
            int_policy: probe::IntProbePolicy,
            pace: &mut job::Pace,
        ) -> Result<ProbeResult, outcome::Contradiction> {
            let mut ctrl = budget::YieldController::new(budget::PassKind::Probe, nonzeros);
            Probe::run_with_controller(
                working,
                nonzeros,
                limit,
                (cliques, implications),
                int_policy,
                &mut ctrl,
                pace,
            )
        }

        pub(crate) fn run_with_controller(
            working: &mut working::Working,
            _nonzeros: u64,
            limit: u64,
            (cliques, implications): (&clique::CliqueTable, &mut clique::ImplicationGraph),
            int_policy: probe::IntProbePolicy,
            unit_ctrl: &mut budget::YieldController,
            pace: &mut job::Pace,
        ) -> Result<ProbeResult, outcome::Contradiction> {
            let Some((unit_candidates, int_candidates)) =
                Probe::candidates(working, (cliques, implications), limit, pace)
            else {
                return Ok(ProbeResult::Stopped);
            };
            if unit_candidates.is_empty() && int_candidates.is_empty() {
                return Ok(ProbeResult::Done {
                    narrowed: Vec::new(),
                    learned_cols: Vec::new(),
                    int_yield: probe::IntProbeYield::None,
                });
            }

            let mut int_ctrl = budget::YieldController::with_spec(
                budget::PassKind::Probe,
                working.live_nonzeros(),
                budget::EffortSpec {
                    min_floor: 2_048,
                    nnz_multiplier: 1,
                    hard_multiplier: 4,
                    min_samples: 8,
                    min_yield_milli: 2,
                },
            );
            let mut narrowed = Vec::new();
            let mut learned_cols = Vec::new();

            if !Probe::run_unit_candidates(
                working,
                &unit_candidates,
                (cliques, implications),
                limit,
                unit_ctrl,
                (&mut narrowed, &mut learned_cols),
                pace,
            )? {
                return Ok(ProbeResult::Stopped);
            }

            let int_yield = match int_policy {
                probe::IntProbePolicy::Skip => probe::IntProbeYield::None,
                probe::IntProbePolicy::Run => {
                    match Probe::run_int_candidates(
                        working,
                        &int_candidates,
                        (cliques, implications),
                        limit,
                        &mut int_ctrl,
                        &mut narrowed,
                        pace,
                    )? {
                        CandidateFlow::Stopped => return Ok(ProbeResult::Stopped),
                        CandidateFlow::Completed(yielded) => yielded,
                    }
                }
            };

            if !implications.is_empty() {
                implications.normalize();
                if working.entries() < limit {
                    let Some(scc_changed) = clique::CliquePass::harvest_scc(
                        working,
                        (cliques, implications),
                        limit,
                        pace,
                    )?
                    else {
                        return Ok(ProbeResult::Stopped);
                    };
                    narrowed.extend(scc_changed);
                }
            }

            narrowed.sort_unstable();
            narrowed.dedup();
            learned_cols.sort_unstable();
            learned_cols.dedup();

            Ok(ProbeResult::Done {
                narrowed,
                learned_cols,
                int_yield,
            })
        }

        fn run_unit_candidates(
            working: &mut working::Working,
            candidates: &[Candidate],
            (cliques, implications): (&clique::CliqueTable, &mut clique::ImplicationGraph),
            limit: u64,
            ctrl: &mut budget::YieldController,
            (narrowed, learned_cols): (&mut Vec<u32>, &mut Vec<u32>),
            pace: &mut job::Pace,
        ) -> Result<bool, outcome::Contradiction> {
            for candidate in candidates {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    break;
                }
                let Ok(col_idx) = usize::try_from(candidate.column) else {
                    continue;
                };
                if working.is_substituted(col_idx)
                    || !probe::ProbeMath::is_unit_span(working.column_view(), col_idx)
                {
                    continue;
                }
                let Some(&bounds) = working.boxes().get(col_idx) else {
                    continue;
                };
                let (lo, hi) = (bounds.lower(), bounds.upper());
                let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
                let branch_impls = (!implications.is_empty()).then_some(&*implications);

                let branch_lo = probe::ProbeMath::propagate_with_implications(
                    &probe::WorkingMatrix::new(working),
                    working.column_view(),
                    candidate.column,
                    lo,
                    probe::Limits::Enforced,
                    branch_cliques,
                    branch_impls,
                );
                let e0 = branch_lo.entries();
                working.charge(e0);
                if pace.step(tally::Tally::read(e0), e0.max(1)) != job::Verdict::Go {
                    return Ok(false);
                }

                let branch_hi = probe::ProbeMath::propagate_with_implications(
                    &probe::WorkingMatrix::new(working),
                    working.column_view(),
                    candidate.column,
                    hi,
                    probe::Limits::Enforced,
                    branch_cliques,
                    branch_impls,
                );
                let e1 = branch_hi.entries();
                working.charge(e1);
                ctrl.record_item(e0.saturating_add(e1).max(1));
                if pace.step(tally::Tally::read(e1), e1.max(1)) != job::Verdict::Go {
                    return Ok(false);
                }

                let col_id = column::Id::new(candidate.column);
                match (branch_lo, branch_hi) {
                    (
                        probe::BranchOutcome::Infeasible { .. },
                        probe::BranchOutcome::Infeasible { .. },
                    ) => {
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: col_id,
                                value: hi,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        ctrl.record_yield(
                            budget::ReductionYield::Fix,
                            u64::try_from(applied.len()).unwrap_or(1),
                        );
                        narrowed.extend(applied);
                        match Probe::close_infeasible(working, candidate.column, pace)? {
                            job::Verdict::Go => {}
                            job::Verdict::Stop(_) => return Ok(false),
                        }
                        break;
                    }
                    (
                        probe::BranchOutcome::Infeasible { .. },
                        probe::BranchOutcome::Open { overlay: map1, .. },
                    ) => {
                        let (bounds_added, extra) =
                            Probe::apply_single_branch(working, &map1, col_id)?;
                        ctrl.record_yield(budget::ReductionYield::Bound, bounds_added);
                        narrowed.extend(extra);
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: col_id,
                                value: hi,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        ctrl.record_yield(
                            budget::ReductionYield::Fix,
                            u64::try_from(applied.len()).unwrap_or(1),
                        );
                        narrowed.extend(applied);
                    }
                    (
                        probe::BranchOutcome::Open { overlay: map0, .. },
                        probe::BranchOutcome::Infeasible { .. },
                    ) => {
                        let (bounds_added, extra) =
                            Probe::apply_single_branch(working, &map0, col_id)?;
                        ctrl.record_yield(budget::ReductionYield::Bound, bounds_added);
                        narrowed.extend(extra);
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: col_id,
                                value: lo,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        ctrl.record_yield(
                            budget::ReductionYield::Fix,
                            u64::try_from(applied.len()).unwrap_or(1),
                        );
                        narrowed.extend(applied);
                    }
                    (
                        probe::BranchOutcome::Open { overlay: map0, .. },
                        probe::BranchOutcome::Open { overlay: map1, .. },
                    ) => {
                        let equivs = if lo == 0 && hi == 1 {
                            Probe::binary_equivalences(working, col_id, &map0, &map1)
                        } else {
                            Vec::new()
                        };
                        let sub_cols: Vec<u32> = equivs
                            .iter()
                            .filter_map(|change| match change {
                                transaction::Change::ProbeSubstitute { column, .. } => {
                                    Some(column.get())
                                }
                                _ => None,
                            })
                            .collect();
                        let tighten_changes: Vec<transaction::Change> =
                            Probe::common_tightenings(working, col_id, &[&map0, &map1])
                                .into_iter()
                                .filter(|change| match change {
                                    transaction::Change::ProbeTighten { column, .. } => {
                                        sub_cols.binary_search(&column.get()).is_err()
                                    }
                                    _ => true,
                                })
                                .collect();
                        if !tighten_changes.is_empty() {
                            let tx = transaction::Transaction::new(Vec::new(), tighten_changes, 0);
                            let applied = working.apply(&tx)?;
                            ctrl.record_yield(
                                budget::ReductionYield::Bound,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            narrowed.extend(applied);
                        }
                        if !equivs.is_empty() {
                            let tx = transaction::Transaction::new(Vec::new(), equivs, 0);
                            let applied = working.apply(&tx)?;
                            ctrl.record_yield(
                                budget::ReductionYield::Fix,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            narrowed.extend(applied);
                        }
                        if !implications.is_empty() {
                            let (learned, cols) = Probe::record_implications(
                                working,
                                col_id,
                                (lo, &map0),
                                (hi, &map1),
                                implications,
                            );
                            ctrl.record_yield(budget::ReductionYield::EdgeOrClique, learned);
                            learned_cols.extend(cols);
                        }
                    }
                }
            }

            Ok(true)
        }

        fn run_int_candidates(
            working: &mut working::Working,
            candidates: &[IntCandidate],
            (cliques, implications): (&clique::CliqueTable, &clique::ImplicationGraph),
            limit: u64,
            ctrl: &mut budget::YieldController,
            narrowed: &mut Vec<u32>,
            pace: &mut job::Pace,
        ) -> Result<CandidateFlow, outcome::Contradiction> {
            let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
            let branch_impls = (!implications.is_empty()).then_some(implications);
            let mut yielded = probe::IntProbeYield::None;

            for candidate in candidates {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    break;
                }
                let Ok(col_idx) = usize::try_from(candidate.column) else {
                    continue;
                };
                if working.is_substituted(col_idx)
                    || working.integrality().get(col_idx) != Some(&column::Integrality::Integer)
                    || open::Open::at(working.opens(), col_idx).any()
                {
                    continue;
                }
                let Some(&bounds) = working.boxes().get(col_idx) else {
                    continue;
                };
                let Some(span) = i128::from(bounds.upper()).checked_sub(i128::from(bounds.lower()))
                else {
                    continue;
                };
                if !(2..=probe::MAX_SHAVE_PROBE_SPAN).contains(&span) {
                    continue;
                }
                let (lo, hi) = (bounds.lower(), bounds.upper());
                let col_id = column::Id::new(candidate.column);
                let mut cand_spent = 0_u64;

                if span <= probe::MAX_INT_PROBE_SPAN {
                    let mut open_branches: Vec<(i64, BTreeMap<u32, probe::BranchBound>)> =
                        Vec::new();
                    let mut refuted_vals: Vec<i64> = Vec::new();
                    for val in lo..=hi {
                        let outcome = probe::ProbeMath::propagate_with_implications(
                            &probe::WorkingMatrix::new(working),
                            working.column_view(),
                            candidate.column,
                            val,
                            probe::Limits::Enforced,
                            branch_cliques,
                            branch_impls,
                        );
                        let spent = outcome.entries();
                        working.charge(spent);
                        cand_spent = cand_spent.saturating_add(spent);
                        if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                            return Ok(CandidateFlow::Stopped);
                        }
                        match outcome {
                            probe::BranchOutcome::Infeasible { .. } => refuted_vals.push(val),
                            probe::BranchOutcome::Open { overlay, .. } => {
                                open_branches.push((val, overlay));
                            }
                        }
                    }
                    ctrl.record_item(cand_spent.max(1));

                    if open_branches.is_empty() {
                        let mut shaves = Vec::new();
                        for next_lo in (lo.saturating_add(1))..hi {
                            shaves.push(transaction::Change::ProbeTighten {
                                column: col_id,
                                side: record::Side::Lower,
                                value: next_lo,
                                probe: col_id,
                            });
                        }
                        shaves.push(transaction::Change::ProbeFix {
                            column: col_id,
                            value: hi,
                        });
                        let tx = transaction::Transaction::new(Vec::new(), shaves, 0);
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            yielded = probe::IntProbeYield::Tightened;
                            ctrl.record_yield(budget::ReductionYield::Fix, 1);
                        }
                        narrowed.extend(applied);
                        match Probe::close_infeasible(working, candidate.column, pace)? {
                            job::Verdict::Go => {}
                            job::Verdict::Stop(_) => return Ok(CandidateFlow::Stopped),
                        }
                        break;
                    }
                    if open_branches.len() == 1
                        && let Some((v_star, map_v)) = open_branches.pop()
                    {
                        let (bounds_added, extra) =
                            Probe::apply_single_branch(working, &map_v, col_id)?;
                        ctrl.record_yield(budget::ReductionYield::Bound, bounds_added);
                        if !extra.is_empty() {
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(extra);
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeFix {
                                column: col_id,
                                value: v_star,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            ctrl.record_yield(
                                budget::ReductionYield::Fix,
                                u64::try_from(applied.len()).unwrap_or(1),
                            );
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(applied);
                        continue;
                    }

                    let mut shave_changes = Vec::new();
                    let mut cur_lo = lo;
                    let mut cur_hi = hi;
                    let mut low_shaves = 0_u32;
                    while cur_lo < cur_hi
                        && low_shaves < probe::MAX_SHAVES_PER_BOUND
                        && refuted_vals.contains(&cur_lo)
                    {
                        cur_lo = cur_lo.saturating_add(1);
                        low_shaves = low_shaves.saturating_add(1);
                        shave_changes.push(transaction::Change::ProbeTighten {
                            column: col_id,
                            side: record::Side::Lower,
                            value: cur_lo,
                            probe: col_id,
                        });
                    }
                    let mut high_shaves = 0_u32;
                    while cur_hi > cur_lo
                        && high_shaves < probe::MAX_SHAVES_PER_BOUND
                        && refuted_vals.contains(&cur_hi)
                    {
                        cur_hi = cur_hi.saturating_sub(1);
                        high_shaves = high_shaves.saturating_add(1);
                        shave_changes.push(transaction::Change::ProbeTighten {
                            column: col_id,
                            side: record::Side::Upper,
                            value: cur_hi,
                            probe: col_id,
                        });
                    }
                    if !shave_changes.is_empty() {
                        let tx = transaction::Transaction::new(Vec::new(), shave_changes, 0);
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            ctrl.record_yield(
                                budget::ReductionYield::Bound,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(applied);
                    }
                    let maps: Vec<&BTreeMap<u32, probe::BranchBound>> =
                        open_branches.iter().map(|(_, map)| map).collect();
                    let tighten_changes = Probe::common_tightenings(working, col_id, &maps);
                    if !tighten_changes.is_empty() {
                        let tx = transaction::Transaction::new(Vec::new(), tighten_changes, 0);
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            ctrl.record_yield(
                                budget::ReductionYield::Bound,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(applied);
                    }
                    continue;
                }

                // Medium-range integers (`4 < u - l <= 64`): boundary shaving only.
                let mut cur_lo = lo;
                let mut cur_hi = hi;
                for _ in 0..probe::MAX_SHAVES_PER_BOUND {
                    if cur_lo >= cur_hi
                        || working.entries() >= limit
                        || !ctrl.status().allows_more()
                    {
                        break;
                    }
                    let outcome = probe::ProbeMath::propagate_with_implications(
                        &probe::WorkingMatrix::new(working),
                        working.column_view(),
                        candidate.column,
                        cur_lo,
                        probe::Limits::Enforced,
                        branch_cliques,
                        branch_impls,
                    );
                    let spent = outcome.entries();
                    working.charge(spent);
                    cand_spent = cand_spent.saturating_add(spent);
                    if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                        return Ok(CandidateFlow::Stopped);
                    }
                    if matches!(outcome, probe::BranchOutcome::Infeasible { .. }) {
                        cur_lo = cur_lo.saturating_add(1);
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeTighten {
                                column: col_id,
                                side: record::Side::Lower,
                                value: cur_lo,
                                probe: col_id,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            ctrl.record_yield(
                                budget::ReductionYield::Bound,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(applied);
                    } else {
                        break;
                    }
                }
                for _ in 0..probe::MAX_SHAVES_PER_BOUND {
                    if cur_hi <= cur_lo
                        || working.entries() >= limit
                        || !ctrl.status().allows_more()
                    {
                        break;
                    }
                    let outcome = probe::ProbeMath::propagate_with_implications(
                        &probe::WorkingMatrix::new(working),
                        working.column_view(),
                        candidate.column,
                        cur_hi,
                        probe::Limits::Enforced,
                        branch_cliques,
                        branch_impls,
                    );
                    let spent = outcome.entries();
                    working.charge(spent);
                    cand_spent = cand_spent.saturating_add(spent);
                    if pace.step(tally::Tally::read(spent), spent.max(1)) != job::Verdict::Go {
                        return Ok(CandidateFlow::Stopped);
                    }
                    if matches!(outcome, probe::BranchOutcome::Infeasible { .. }) {
                        cur_hi = cur_hi.saturating_sub(1);
                        let tx = transaction::Transaction::new(
                            Vec::new(),
                            vec![transaction::Change::ProbeTighten {
                                column: col_id,
                                side: record::Side::Upper,
                                value: cur_hi,
                                probe: col_id,
                            }],
                            0,
                        );
                        let applied = working.apply(&tx)?;
                        if !applied.is_empty() {
                            ctrl.record_yield(
                                budget::ReductionYield::Bound,
                                u64::try_from(applied.len()).unwrap_or(0),
                            );
                            yielded = probe::IntProbeYield::Tightened;
                        }
                        narrowed.extend(applied);
                    } else {
                        break;
                    }
                }
                ctrl.record_item(cand_spent.max(1));
            }

            Ok(CandidateFlow::Completed(yielded))
        }

        // Collect unit-span and bounded general-integer probe candidates appearing in at least two
        // distinct live non-`Aside` rows, prioritizing 2-term and clique reach.
        fn candidates(
            working: &mut working::Working,
            (cliques, _implications): (&clique::CliqueTable, &clique::ImplicationGraph),
            limit: u64,
            pace: &mut job::Pace,
        ) -> Option<(Vec<Candidate>, Vec<IntCandidate>)> {
            let num_columns = working.boxes().len();
            let mut degree = vec![0_usize; num_columns];
            let mut two_term_degree = vec![0_usize; num_columns];
            let mut two_var_eq_binary = vec![BinaryEqPresence::Absent; num_columns];

            for listed in working.rows() {
                if listed.liveness() != liveness::Liveness::Live
                    || listed.guard() == guard::Guard::Aside
                {
                    continue;
                }
                let mut first_col: Option<u32> = None;
                let mut second_col: Option<u32> = None;
                let mut live_count = 0_usize;
                for &(col_slot, coeff) in listed.terms() {
                    if coeff == 0 {
                        continue;
                    }
                    let Ok(col_idx) = usize::try_from(col_slot) else {
                        continue;
                    };
                    if working.settled(col_idx) || working.is_substituted(col_idx) {
                        continue;
                    }
                    live_count = live_count.saturating_add(1);
                    if live_count == 1 {
                        first_col = Some(col_slot);
                    } else if live_count == 2 {
                        second_col = Some(col_slot);
                    } else {
                        break;
                    }
                }
                if live_count == 2
                    && let (Some(c0), Some(c1)) = (first_col, second_col)
                    && c0 != c1
                {
                    let (Ok(i0), Ok(i1)) = (usize::try_from(c0), usize::try_from(c1)) else {
                        continue;
                    };
                    let col_view = working.column_view();
                    let eligible_pair = (probe::ProbeMath::is_unit_span(col_view, i0)
                        && probe::ProbeMath::is_unit_span(col_view, i1))
                        || (is_shave_int(col_view, i0) && is_shave_int(col_view, i1));
                    if eligible_pair {
                        if let Some(d) = two_term_degree.get_mut(i0) {
                            *d = d.saturating_add(1);
                        }
                        if let Some(d) = two_term_degree.get_mut(i1) {
                            *d = d.saturating_add(1);
                        }
                    }
                    if listed.lower().is_some() && listed.lower() == listed.upper() {
                        if probe::ProbeMath::is_binary(col_view, i0)
                            && let Some(flag) = two_var_eq_binary.get_mut(i0)
                        {
                            *flag = BinaryEqPresence::Present;
                        }
                        if probe::ProbeMath::is_binary(col_view, i1)
                            && let Some(flag) = two_var_eq_binary.get_mut(i1)
                        {
                            *flag = BinaryEqPresence::Present;
                        }
                    }
                }
            }

            let mut eligible_unit = vec![UnitEligibility::Ineligible; num_columns];
            let mut lock_scores = vec![0_usize; num_columns];
            let mut int_candidates = Vec::new();
            for col_idx in 0..num_columns {
                if working.entries() >= limit {
                    break;
                }
                if working.is_substituted(col_idx) {
                    continue;
                }
                let col_view = working.column_view();
                let is_unit = probe::ProbeMath::is_unit_span(col_view, col_idx);
                let int_span = if !is_unit
                    && working.integrality().get(col_idx) == Some(&column::Integrality::Integer)
                    && !open::Open::at(working.opens(), col_idx).any()
                {
                    working.boxes().get(col_idx).and_then(|b| {
                        let w = i128::from(b.upper()).checked_sub(i128::from(b.lower()))?;
                        (2..=probe::MAX_SHAVE_PROBE_SPAN)
                            .contains(&w)
                            .then(|| u64::try_from(w).ok())
                            .flatten()
                    })
                } else {
                    None
                };
                if !is_unit && int_span.is_none() {
                    continue;
                }
                let (scan, non_aside_scan, col_degree, lock_score) = {
                    let Some(incident) = working.by_column().get(col_idx) else {
                        continue;
                    };
                    let scan = u64::try_from(incident.len()).unwrap_or(u64::MAX);
                    let mut non_aside_scan = 0_u64;
                    let mut col_degree = 0_usize;
                    let mut up_locks = 0_usize;
                    let mut down_locks = 0_usize;
                    let mut prev: Option<u32> = None;
                    for &(row_slot, coeff) in incident {
                        let Ok(row_idx) = usize::try_from(row_slot) else {
                            continue;
                        };
                        let Some(listed) = working.rows().get(row_idx) else {
                            continue;
                        };
                        if listed.guard() == guard::Guard::Aside {
                            continue;
                        }
                        non_aside_scan = non_aside_scan.saturating_add(1);
                        if coeff == 0 || prev == Some(row_slot) {
                            continue;
                        }
                        prev = Some(row_slot);
                        if listed.liveness() == liveness::Liveness::Live {
                            col_degree = col_degree.saturating_add(1);
                            let rising = listed.upper().is_some();
                            let falling = listed.lower().is_some();
                            if coeff > 0 {
                                up_locks = up_locks.saturating_add(usize::from(rising));
                                down_locks = down_locks.saturating_add(usize::from(falling));
                            } else {
                                up_locks = up_locks.saturating_add(usize::from(falling));
                                down_locks = down_locks.saturating_add(usize::from(rising));
                            }
                        }
                    }
                    let lock_score = up_locks
                        .min(down_locks)
                        .saturating_mul(2)
                        .saturating_add(up_locks.saturating_add(down_locks));
                    (scan, non_aside_scan, col_degree, lock_score)
                };
                working.charge(non_aside_scan);
                if pace.step(tally::Tally::read(scan), scan.max(1)) != job::Verdict::Go {
                    return None;
                }
                if let Some(slot) = degree.get_mut(col_idx) {
                    *slot = col_degree;
                }
                if let Some(slot) = lock_scores.get_mut(col_idx) {
                    *slot = lock_score;
                }
                if (2..=probe::MAX_CANDIDATE_DEGREE).contains(&col_degree) {
                    if is_unit {
                        if let Some(flag) = eligible_unit.get_mut(col_idx) {
                            *flag = UnitEligibility::Eligible;
                        }
                    } else if let Some(span_width) = int_span
                        && let Ok(col_u32) = u32::try_from(col_idx)
                    {
                        let two = two_term_degree.get(col_idx).copied().unwrap_or(0);
                        int_candidates.push(IntCandidate {
                            span_width,
                            score: two
                                .saturating_mul(4)
                                .saturating_add(lock_score)
                                .saturating_add(col_degree),
                            column: col_u32,
                        });
                    }
                }
            }

            let mut unit_candidates = Vec::new();
            for col_idx in 0..num_columns {
                if eligible_unit.get(col_idx) != Some(&UnitEligibility::Eligible)
                    || two_var_eq_binary.get(col_idx) == Some(&BinaryEqPresence::Present)
                {
                    continue;
                }
                if let Ok(column) = u32::try_from(col_idx) {
                    let deg = degree.get(col_idx).copied().unwrap_or(0);
                    let two = two_term_degree.get(col_idx).copied().unwrap_or(0);
                    let lock = lock_scores.get(col_idx).copied().unwrap_or(0);
                    let neg = clique::Literal::new(column, clique::Polarity::Negated);
                    let pos = clique::Literal::new(column, clique::Polarity::Positive);
                    let clique_degree = neg
                        .map_or(0, |l| cliques.by_literal(l).len())
                        .saturating_add(pos.map_or(0, |l| cliques.by_literal(l).len()));
                    let score = two
                        .saturating_mul(8)
                        .saturating_add(clique_degree.saturating_mul(6))
                        .saturating_add(lock)
                        .saturating_add(deg);
                    unit_candidates.push(Candidate { score, column });
                }
            }

            unit_candidates.sort_unstable_by_key(|c| (Reverse(c.score), c.column));
            int_candidates.sort_unstable_by_key(|c| (c.span_width, Reverse(c.score), c.column));

            Some((unit_candidates, int_candidates))
        }

        // Apply all tightenings/fixings proved by the single surviving branch when all other
        // branches of `probe` were refuted.
        fn apply_single_branch(
            working: &mut working::Working,
            map: &BTreeMap<u32, probe::BranchBound>,
            probe: column::Id,
        ) -> Result<(u64, Vec<u32>), outcome::Contradiction> {
            let mut changes = Vec::new();
            let boxes = working.boxes();
            let opens = working.opens();
            for (&col_slot, &bb) in map {
                if col_slot == probe.get() {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if working.is_substituted(col_idx) {
                    continue;
                }
                let Some(&cur) = boxes.get(col_idx) else {
                    continue;
                };
                let cur_open = open::Open::at(opens, col_idx);
                let col_id = column::Id::new(col_slot);
                if !bb.open.lower && (cur_open.lower || bb.bounds.lower() > cur.lower()) {
                    changes.push(transaction::Change::ProbeTighten {
                        column: col_id,
                        side: record::Side::Lower,
                        value: bb.bounds.lower(),
                        probe,
                    });
                }
                if !bb.open.upper && (cur_open.upper || bb.bounds.upper() < cur.upper()) {
                    changes.push(transaction::Change::ProbeTighten {
                        column: col_id,
                        side: record::Side::Upper,
                        value: bb.bounds.upper(),
                        probe,
                    });
                }
            }
            if changes.is_empty() {
                return Ok((0, Vec::new()));
            }
            let tx = transaction::Transaction::new(Vec::new(), changes, 0);
            let applied = working.apply(&tx)?;
            let count = u64::try_from(applied.len()).unwrap_or(0);

            Ok((count, applied))
        }

        // Detect eligible binary equivalences/complements (`y = probe` or `y = 1 - probe`) from
        // two open branch overlays on `[0, 1]`.
        fn binary_equivalences(
            working: &working::Working,
            probe: column::Id,
            map0: &BTreeMap<u32, probe::BranchBound>,
            map1: &BTreeMap<u32, probe::BranchBound>,
        ) -> Vec<transaction::Change> {
            let mut changes = Vec::new();
            for (&col_slot, &b0) in map0 {
                if col_slot == probe.get() {
                    continue;
                }
                let Some(&b1) = map1.get(&col_slot) else {
                    continue;
                };
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if working.is_substituted(col_idx)
                    || working.protected().column(col_idx) != guard::Guard::Open
                    || working.in_protected_objective(col_idx)
                    || !probe::ProbeMath::is_binary(working.column_view(), col_idx)
                {
                    continue;
                }
                if b0.open.any()
                    || b1.open.any()
                    || b0.bounds.lower() != b0.bounds.upper()
                    || b1.bounds.lower() != b1.bounds.upper()
                {
                    continue;
                }
                let v0 = b0.bounds.lower();
                let v1 = b1.bounds.lower();
                let relation = match (v0, v1) {
                    (0, 1) => record::Relation::Direct,
                    (1, 0) => record::Relation::Complemented,
                    _ => continue,
                };
                let all_open = working.by_column().get(col_idx).is_some_and(|rows| {
                    rows.iter().all(|&(r, _)| {
                        usize::try_from(r)
                            .ok()
                            .and_then(|r_idx| working.rows().get(r_idx))
                            .is_none_or(|listed| {
                                listed.liveness() == liveness::Liveness::Removed
                                    || listed.guard() == guard::Guard::Open
                            })
                    })
                });
                if all_open {
                    changes.push(transaction::Change::ProbeSubstitute {
                        column: column::Id::new(col_slot),
                        target: probe,
                        relation,
                    });
                }
            }

            changes
        }

        // Feed single-branch unit-span fixings and bound tightenings into `ImplicationGraph`.
        fn record_implications(
            working: &working::Working,
            probe: column::Id,
            (lo_val, map0): (i64, &BTreeMap<u32, probe::BranchBound>),
            (hi_val, map1): (i64, &BTreeMap<u32, probe::BranchBound>),
            implications: &mut clique::ImplicationGraph,
        ) -> (u64, Vec<u32>) {
            let mut points = 0_u64;
            let mut learned_cols = Vec::new();
            let boxes = working.boxes();
            let opens = working.opens();
            let col_view = working.column_view();
            let witness = clique::Witness::Probed(probe);
            for (branch_val, map) in [(lo_val, map0), (hi_val, map1)] {
                let Some(pol) = clique::unit_polarity(col_view, probe.get(), branch_val) else {
                    continue;
                };
                let Some(from_lit) = clique::Literal::new(probe.get(), pol) else {
                    continue;
                };
                for (&col_slot, &bb) in map {
                    if col_slot == probe.get() {
                        continue;
                    }
                    let Ok(col_idx) = usize::try_from(col_slot) else {
                        continue;
                    };
                    if working.is_substituted(col_idx) {
                        continue;
                    }
                    if probe::ProbeMath::is_unit_span(col_view, col_idx)
                        && !bb.open.any()
                        && bb.bounds.lower() == bb.bounds.upper()
                        && let Some(to_pol) =
                            clique::unit_polarity(col_view, col_slot, bb.bounds.lower())
                        && let Some(to_lit) = clique::Literal::new(col_slot, to_pol)
                    {
                        implications.add_implication(from_lit, to_lit, witness);
                        points = points.saturating_add(1);
                        learned_cols.push(probe.get());
                        learned_cols.push(col_slot);
                        continue;
                    }
                    let Some(&orig) = boxes.get(col_idx) else {
                        continue;
                    };
                    let orig_open = open::Open::at(opens, col_idx);
                    if !bb.open.lower && (orig_open.lower || bb.bounds.lower() > orig.lower()) {
                        implications.add_implied_bound(
                            from_lit,
                            col_slot,
                            record::Side::Lower,
                            bb.bounds.lower(),
                            witness,
                        );
                        points = points.saturating_add(1);
                        learned_cols.push(probe.get());
                    }
                    if !bb.open.upper && (orig_open.upper || bb.bounds.upper() < orig.upper()) {
                        implications.add_implied_bound(
                            from_lit,
                            col_slot,
                            record::Side::Upper,
                            bb.bounds.upper(),
                            witness,
                        );
                        points = points.saturating_add(1);
                        learned_cols.push(probe.get());
                    }
                }
            }

            (points, learned_cols)
        }

        // After committing `col = hi` (justified by all other values infeasible), run exact
        // `Clean` + `Activity` propagation from `col` so `Working` records intermediate
        // `Tightened` steps and returns a replay-verifiable `Contradiction`.
        fn close_infeasible(
            working: &mut working::Working,
            col_slot: u32,
            pace: &mut job::Pace,
        ) -> Result<job::Verdict, outcome::Contradiction> {
            let mut dirty = working.rows_of(&[col_slot]);
            for _ in 0..probe::REPLAY_MAX_BRANCH_PASSES {
                if dirty.is_empty() {
                    break;
                }
                let before = working.entries();
                let found = clean::Clean::run(&view::Primal::new(working), &dirty);
                presolve::Presolve::apply(working, &found)?;
                let found = activity::Activity::run(&view::Primal::new(working), &dirty);
                let step_narrowed = presolve::Presolve::apply(working, &found)?;
                let spent = working.entries().saturating_sub(before);
                let verdict = pace.step(tally::Tally::read(spent), spent.max(1));
                if verdict != job::Verdict::Go {
                    return Ok(verdict);
                }
                dirty = working.rows_of(&step_narrowed);
            }

            Ok(job::Verdict::Go)
        }

        // Intersect all surviving open branch overlays on every column `k != probe` narrowed in
        // every branch, returning exact `ProbeTighten` changes in ascending column order.
        fn common_tightenings(
            working: &working::Working,
            probe: column::Id,
            maps: &[&BTreeMap<u32, probe::BranchBound>],
        ) -> Vec<transaction::Change> {
            let Some(first) = maps.first() else {
                return Vec::new();
            };
            let boxes = working.boxes();
            let opens = working.opens();
            let mut changes = Vec::new();
            for (&col_slot, &b0) in *first {
                if col_slot == probe.get() {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if working.is_substituted(col_idx) {
                    continue;
                }
                let Some(&cur) = boxes.get(col_idx) else {
                    continue;
                };
                let cur_open = open::Open::at(opens, col_idx);
                let col_id = column::Id::new(col_slot);
                let mut all_lower = !b0.open.lower;
                let mut common_lo = b0.bounds.lower();
                let mut all_upper = !b0.open.upper;
                let mut common_hi = b0.bounds.upper();
                for map in maps.iter().skip(1) {
                    let Some(&other) = map.get(&col_slot) else {
                        all_lower = false;
                        all_upper = false;
                        break;
                    };
                    if other.open.lower {
                        all_lower = false;
                    } else {
                        common_lo = common_lo.min(other.bounds.lower());
                    }
                    if other.open.upper {
                        all_upper = false;
                    } else {
                        common_hi = common_hi.max(other.bounds.upper());
                    }
                }
                if all_lower && (cur_open.lower || common_lo > cur.lower()) {
                    changes.push(transaction::Change::ProbeTighten {
                        column: col_id,
                        side: record::Side::Lower,
                        value: common_lo,
                        probe,
                    });
                }
                if all_upper && (cur_open.upper || common_hi < cur.upper()) {
                    changes.push(transaction::Change::ProbeTighten {
                        column: col_id,
                        side: record::Side::Upper,
                        value: common_hi,
                        probe,
                    });
                }
            }

            changes
        }
    }

    fn is_shave_int(columns: crate::presolve::working::row::ColumnView<'_>, slot: usize) -> bool {
        columns.kinds.get(slot) == Some(&column::Integrality::Integer)
            && !open::Open::at(columns.opens, slot).any()
            && columns.boxes.get(slot).is_some_and(|b| {
                i128::from(b.upper())
                    .checked_sub(i128::from(b.lower()))
                    .is_some_and(|w| w > 0 && w <= probe::MAX_SHAVE_PROBE_SPAN)
            })
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Candidate {
        score: usize,
        column: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct IntCandidate {
        span_width: u64,
        score: usize,
        column: u32,
    }
}
pub(crate) mod substitute {
    //! Exact capped unit-pivot implied-free equality substitution.
    //!
    //! # References
    //!
    //! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
    //! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

    use std::cmp::Ordering;

    use crate::control::{job, tally};
    use crate::model::{column, row};
    use crate::presolve::protected::guard;
    use crate::presolve::working::reshape::objective;
    use crate::presolve::working::row::{liveness, open};
    use crate::presolve::working::substitute;
    use crate::presolve::{budget, transaction, working};

    // Exact capped unit-pivot implied-free equality substitution over live `Guard::Open` equality rows
    // with `2 <= live_len <= MAX_LIVE_LEN`. Candidates in each row are ordered deterministically by
    // ascending live column degree and then canonical column slot; each accepted substitution commits
    // atomically through `Working::apply` so subsequent rows immediately see updated incidences and
    // never form substitution cycles. Every scanned row, incidence list, objective scan, and simulated
    // rewrite step is metered to both `working` and `pace`, aborting immediately on a stop verdict or
    // when `working.entries()` reaches `limit`.
    pub(crate) struct Substitute;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum ObjHit {
        Absent,
        Present,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct PivotCandidate {
        obj_hit: ObjHit,
        live_degree: usize,
        col_slot: u32,
        coeff: i64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum DegreePolicy {
        UnitEq2Only,
        Full,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SingletonMode {
        ImpliedFree,
        BoundToRange,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TermIntegrality {
        AllInteger,
        Mixed,
    }

    impl TermIntegrality {
        fn all_integer(flag: bool) -> TermIntegrality {
            match flag {
                true => TermIntegrality::AllInteger,
                false => TermIntegrality::Mixed,
            }
        }
    }

    struct SingletonEquality<'a> {
        eff_rhs: i128,
        live: &'a [(u32, i64)],
        fixed: TermIntegrality,
        live_terms: TermIntegrality,
    }

    impl Substitute {
        pub(crate) fn run(
            working: &mut working::Working,
            rows: &[u32],
            limit: u64,
            pace: &mut job::Pace,
        ) -> job::Verdict {
            Substitute::run_with_policy(
                working,
                rows,
                limit,
                DegreePolicy::Full,
                (
                    working.live_nonzeros(),
                    budget::PassKind::DoubletonSubstitute.default_spec(),
                ),
                pace,
            )
        }

        pub(crate) fn run_unit_eq2_within_spec(
            working: &mut working::Working,
            rows: &[u32],
            limit: u64,
            (ctrl_nonzeros, ctrl_spec): (u64, budget::EffortSpec),
            pace: &mut job::Pace,
        ) -> job::Verdict {
            Substitute::run_with_policy(
                working,
                rows,
                limit,
                DegreePolicy::UnitEq2Only,
                (ctrl_nonzeros, ctrl_spec),
                pace,
            )
        }

        fn run_with_policy(
            working: &mut working::Working,
            rows: &[u32],
            limit: u64,
            policy: DegreePolicy,
            (ctrl_nonzeros, ctrl_spec): (u64, budget::EffortSpec),
            pace: &mut job::Pace,
        ) -> job::Verdict {
            let mut ordered_rows: Vec<(usize, usize, usize, u32)> = Vec::new();
            for &row_slot in rows {
                let Ok(row_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let Some(listed) = working.rows().get(row_idx) else {
                    continue;
                };
                if listed.liveness() != liveness::Liveness::Live
                    || listed.guard() != guard::Guard::Open
                    || listed.lower().is_none()
                    || listed.lower() != listed.upper()
                {
                    continue;
                }
                let min_deg = listed
                    .terms()
                    .iter()
                    .filter(|&&(_, a)| a != 0)
                    .filter_map(|&(col, _)| {
                        usize::try_from(col)
                            .ok()
                            .and_then(|idx| working.by_column().get(idx))
                            .map(Vec::len)
                    })
                    .min()
                    .unwrap_or(usize::MAX);
                ordered_rows.push((
                    listed.terms().len().saturating_add(min_deg),
                    min_deg,
                    listed.terms().len(),
                    row_slot,
                ));
            }
            ordered_rows.sort_unstable();

            let mut ctrl = budget::YieldController::with_spec(
                budget::PassKind::DoubletonSubstitute,
                ctrl_nonzeros,
                ctrl_spec,
            );
            let mut singleton_queue: Vec<u32> = Vec::new();
            for &(_, _, _, row_slot) in &ordered_rows {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    break;
                }
                let Ok(row_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let (read, folded) = {
                    let Some(listed) = working.rows().get(row_idx) else {
                        continue;
                    };
                    if listed.liveness() != liveness::Liveness::Live
                        || listed.guard() != guard::Guard::Open
                        || listed.lower().is_none()
                        || listed.lower() != listed.upper()
                    {
                        continue;
                    }
                    let read = listed.entries();
                    let folded = substitute::SubMath::fold_equality(
                        listed.terms(),
                        listed.lower(),
                        listed.upper(),
                        working.boxes(),
                        working.opens(),
                        working.integrality(),
                    );
                    (read, folded)
                };
                working.charge(read);
                ctrl.charge_work(read.max(1));
                let status = pace.step(tally::Tally::read(read), read.max(1));
                if status != job::Verdict::Go {
                    return status;
                }
                let Some((eff_rhs, live, fixed_all_int)) = folded else {
                    continue;
                };
                if live.len() < 2 || (policy == DegreePolicy::UnitEq2Only && live.len() != 2) {
                    continue;
                }
                ctrl.record_item(0);
                let long_row = live.len() > substitute::MAX_LIVE_LEN;
                let live_all_int = live.iter().all(|&(slot, _)| {
                    usize::try_from(slot)
                        .ok()
                        .and_then(|idx| working.integrality().get(idx))
                        == Some(&column::Integrality::Integer)
                });

                let entries_before_pivot = working.entries();
                let mut chosen: Option<u32> = None;
                if policy == DegreePolicy::UnitEq2Only
                    || live.len() <= substitute::MAX_DEG2_LIVE_LEN
                {
                    // Collect eligible divisible-pivot columns cheaply using raw incidence length
                    // first, so high-degree hub columns are never scanned when a low-degree
                    // implied-free pivot already succeeds.
                    let mut raw_candidates: Vec<(usize, ObjHit, u32, i64)> = Vec::new();
                    for &(col_slot, a_k) in &live {
                        let a_k_i128 = i128::from(a_k);
                        let divisible = a_k != 0
                            && eff_rhs.checked_rem(a_k_i128) == Some(0)
                            && (a_k == 1
                                || a_k == -1
                                || live.iter().all(|&(_, a_j)| {
                                    i128::from(a_j).checked_rem(a_k_i128) == Some(0)
                                }));
                        if !divisible {
                            continue;
                        }
                        let Ok(col_idx) = usize::try_from(col_slot) else {
                            continue;
                        };
                        if working.is_substituted(col_idx)
                            || working.protected().column(col_idx) != guard::Guard::Open
                            || working.in_protected_objective(col_idx)
                        {
                            continue;
                        }
                        let Some(&kind_k) = working.integrality().get(col_idx) else {
                            continue;
                        };
                        if kind_k == column::Integrality::Integer
                            && !(fixed_all_int && live_all_int)
                        {
                            continue;
                        }
                        let Some(incident) = working.by_column().get(col_idx) else {
                            continue;
                        };
                        let obj_hit = match working
                            .objectives()
                            .iter()
                            .any(|obj| obj.contains(col_slot))
                        {
                            true => ObjHit::Present,
                            false => ObjHit::Absent,
                        };
                        raw_candidates.push((incident.len(), obj_hit, col_slot, a_k));
                    }
                    raw_candidates.sort_unstable_by_key(|&(raw_deg, obj_hit, col_slot, _)| {
                        (raw_deg, obj_hit, col_slot)
                    });

                    let has_hub = raw_candidates
                        .last()
                        .is_some_and(|&(deg, _, _, _)| deg > 64);
                    let mut offset = 0_usize;
                    while offset < raw_candidates.len()
                        && chosen.is_none()
                        && working.entries() < limit
                        && ctrl.status().allows_more()
                    {
                        let threshold = if has_hub {
                            raw_candidates
                                .get(offset)
                                .map_or(usize::MAX, |&(deg, _, _, _)| deg.saturating_add(8))
                        } else {
                            usize::MAX
                        };
                        let mut batch_end = offset;
                        while batch_end < raw_candidates.len()
                            && raw_candidates
                                .get(batch_end)
                                .is_some_and(|&(deg, _, _, _)| deg <= threshold)
                        {
                            batch_end = batch_end.saturating_add(1);
                        }
                        let mut candidates: Vec<PivotCandidate> = Vec::new();
                        for &(_, obj_hit, col_slot, a_k) in
                            raw_candidates.get(offset..batch_end).unwrap_or_default()
                        {
                            if working.entries() >= limit || !ctrl.status().allows_more() {
                                break;
                            }
                            if substitute::SubMath::build_implied_free(
                                eff_rhs,
                                &live,
                                col_slot,
                                a_k,
                                working.boxes(),
                                working.opens(),
                                substitute::Limits::Enforced,
                            )
                            .is_none()
                            {
                                continue;
                            }
                            let Ok(col_idx) = usize::try_from(col_slot) else {
                                continue;
                            };
                            let (scan, all_open, live_degree) = {
                                let Some(incident) = working.by_column().get(col_idx) else {
                                    continue;
                                };
                                let scan = u64::try_from(incident.len()).unwrap_or(u64::MAX);
                                let mut all_open = true;
                                let mut live_degree = 0_usize;
                                for &(other_slot, _) in incident {
                                    let Ok(other_idx) = usize::try_from(other_slot) else {
                                        all_open = false;
                                        break;
                                    };
                                    let Some(other) = working.rows().get(other_idx) else {
                                        continue;
                                    };
                                    if other.liveness() != liveness::Liveness::Live {
                                        continue;
                                    }
                                    if other.guard() != guard::Guard::Open {
                                        all_open = false;
                                        break;
                                    }
                                    live_degree = live_degree.saturating_add(1);
                                }
                                (scan, all_open, live_degree)
                            };
                            working.charge(scan);
                            ctrl.charge_work(scan);
                            let status = pace.step(tally::Tally::read(scan), scan.max(1));
                            if status != job::Verdict::Go {
                                return status;
                            }
                            if all_open && (!long_row || live_degree <= 2) {
                                candidates.push(PivotCandidate {
                                    obj_hit,
                                    live_degree,
                                    col_slot,
                                    coeff: a_k,
                                });
                            }
                        }
                        if !ctrl.status().allows_more() {
                            break;
                        }
                        candidates.sort_unstable_by_key(|c| (c.obj_hit, c.live_degree, c.col_slot));
                        chosen = match Substitute::select_pivot(
                            working,
                            row_slot,
                            (eff_rhs, &live),
                            &candidates,
                            limit,
                            &mut ctrl,
                            pace,
                        ) {
                            Ok(choice) => choice,
                            Err(status) => return status,
                        };
                        offset = batch_end;
                    }
                }
                let _ = entries_before_pivot;
                if let Some(col_slot) = chosen {
                    let row_id = row::Id::new(row_slot);
                    let col_id = column::Id::new(col_slot);
                    let before = working.entries();
                    let tx = transaction::Transaction::new(
                        vec![transaction::Condition::Live(row_id)],
                        vec![transaction::Change::Substitute {
                            column: col_id,
                            row: row_id,
                        }],
                        0,
                    );
                    let _ = working.apply(&tx);
                    let spent = working.entries().saturating_sub(before);
                    ctrl.charge_work(spent);
                    ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                    let status = pace.step(tally::Tally::read(spent), spent.max(1));
                    if status != job::Verdict::Go {
                        return status;
                    }
                } else if policy == DegreePolicy::Full {
                    singleton_queue.push(row_slot);
                }
            }

            if policy == DegreePolicy::Full {
                for &row_slot in &singleton_queue {
                    if working.entries() >= limit || !ctrl.status().allows_more() {
                        break;
                    }
                    let Ok(row_idx) = usize::try_from(row_slot) else {
                        continue;
                    };
                    let (read, folded) = {
                        let Some(listed) = working.rows().get(row_idx) else {
                            continue;
                        };
                        if listed.liveness() != liveness::Liveness::Live
                            || listed.guard() != guard::Guard::Open
                            || listed.lower().is_none()
                            || listed.lower() != listed.upper()
                        {
                            continue;
                        }
                        let read = listed.entries();
                        let folded = substitute::SubMath::fold_equality(
                            listed.terms(),
                            listed.lower(),
                            listed.upper(),
                            working.boxes(),
                            working.opens(),
                            working.integrality(),
                        );
                        (read, folded)
                    };
                    working.charge(read);
                    ctrl.record_item(read.max(1));
                    let status = pace.step(tally::Tally::read(read), read.max(1));
                    if status != job::Verdict::Go {
                        return status;
                    }
                    let Some((eff_rhs, live, fixed_all_int)) = folded else {
                        continue;
                    };
                    if live.len() < 2 {
                        continue;
                    }
                    let live_terms = TermIntegrality::all_integer(live.iter().all(|&(slot, _)| {
                        usize::try_from(slot)
                            .ok()
                            .and_then(|idx| working.integrality().get(idx))
                            == Some(&column::Integrality::Integer)
                    }));
                    let singleton = match Substitute::select_singleton_pivot(
                        working,
                        row_slot,
                        SingletonEquality {
                            eff_rhs,
                            live: &live,
                            fixed: TermIntegrality::all_integer(fixed_all_int),
                            live_terms,
                        },
                        limit,
                        &mut ctrl,
                        pace,
                    ) {
                        Ok(choice) => choice,
                        Err(status) => return status,
                    };
                    if let Some((col_slot, mode)) = singleton {
                        let row_id = row::Id::new(row_slot);
                        let col_id = column::Id::new(col_slot);
                        let change = match mode {
                            SingletonMode::ImpliedFree => transaction::Change::Substitute {
                                column: col_id,
                                row: row_id,
                            },
                            SingletonMode::BoundToRange => transaction::Change::BoundSubstitute {
                                column: col_id,
                                row: row_id,
                            },
                        };
                        let before = working.entries();
                        let tx = transaction::Transaction::new(
                            vec![transaction::Condition::Live(row_id)],
                            vec![change],
                            0,
                        );
                        let _ = working.apply(&tx);
                        let spent = working.entries().saturating_sub(before);
                        ctrl.charge_work(spent);
                        ctrl.record_yield(budget::ReductionYield::RowElim, 1);
                        let status = pace.step(tally::Tally::read(spent), spent.max(1));
                        if status != job::Verdict::Go {
                            return status;
                        }
                    }
                }
            }
            job::Verdict::Go
        }

        fn select_singleton_pivot(
            working: &mut working::Working,
            row_slot: u32,
            eq: SingletonEquality<'_>,
            limit: u64,
            ctrl: &mut budget::YieldController,
            pace: &mut job::Pace,
        ) -> Result<Option<(u32, SingletonMode)>, job::Verdict> {
            let Ok(row_idx) = usize::try_from(row_slot) else {
                return Ok(None);
            };
            let mut best_bound: Option<u32> = None;
            for &(col_slot, a_k) in eq.live {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    break;
                }
                if a_k == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if working.is_substituted(col_idx)
                    || working.protected().column(col_idx) != guard::Guard::Open
                    || working.in_protected_objective(col_idx)
                    || working
                        .objectives()
                        .iter()
                        .any(|obj| obj.contains(col_slot))
                {
                    continue;
                }
                let Some(&kind_k) = working.integrality().get(col_idx) else {
                    continue;
                };
                if kind_k == column::Integrality::Integer
                    && !(eq.fixed == TermIntegrality::AllInteger
                        && eq.live_terms == TermIntegrality::AllInteger)
                {
                    continue;
                }
                let free_k = open::Open::at(working.opens(), col_idx);
                let mode = match free_k.lower && free_k.upper {
                    true => SingletonMode::ImpliedFree,
                    false => SingletonMode::BoundToRange,
                };
                if mode == SingletonMode::BoundToRange && best_bound.is_some() {
                    continue;
                }
                let a_k_i128 = i128::from(a_k);
                let divisible = eq.eff_rhs.checked_rem(a_k_i128) == Some(0)
                    && (a_k == 1
                        || a_k == -1
                        || eq
                            .live
                            .iter()
                            .all(|&(_, a_j)| i128::from(a_j).checked_rem(a_k_i128) == Some(0)));
                if !divisible {
                    continue;
                }
                let (scan, is_singleton) = {
                    let Some(incident) = working.by_column().get(col_idx) else {
                        continue;
                    };
                    let mut scan = 0_u64;
                    let mut saw_defining = false;
                    let mut singleton_only = true;
                    for &(other_slot, a) in incident {
                        scan = scan.saturating_add(1);
                        if other_slot == row_slot {
                            if a != 0 {
                                saw_defining = true;
                            }
                            continue;
                        }
                        if a == 0 {
                            continue;
                        }
                        let live = usize::try_from(other_slot)
                            .ok()
                            .and_then(|idx| working.rows().get(idx))
                            .is_some_and(|listed| listed.liveness() == liveness::Liveness::Live);
                        if live {
                            singleton_only = false;
                            break;
                        }
                    }
                    (scan, singleton_only && saw_defining)
                };
                working.charge(scan);
                ctrl.charge_work(scan);
                let status = pace.step(tally::Tally::read(scan), scan.max(1));
                if status != job::Verdict::Go {
                    return Err(status);
                }
                if !is_singleton {
                    continue;
                }
                let valid = match mode {
                    SingletonMode::ImpliedFree => substitute::SubMath::build_implied_free(
                        eq.eff_rhs,
                        eq.live,
                        col_slot,
                        a_k,
                        working.boxes(),
                        working.opens(),
                        substitute::Limits::Enforced,
                    )
                    .is_some(),
                    SingletonMode::BoundToRange => {
                        let row_entries = working
                            .rows()
                            .get(row_idx)
                            .map_or(0, |listed| listed.entries());
                        working.charge(row_entries);
                        ctrl.charge_work(row_entries);
                        let status = pace.step(tally::Tally::read(row_entries), row_entries.max(1));
                        if status != job::Verdict::Go {
                            return Err(status);
                        }
                        working.rows().get(row_idx).is_some_and(|listed| {
                            substitute::SubMath::extract_bound_substitution(
                                listed.terms(),
                                listed.lower(),
                                listed.upper(),
                                working.column_view(),
                                col_slot,
                                substitute::Limits::Enforced,
                            )
                            .is_some()
                        })
                    }
                };
                if valid {
                    match mode {
                        SingletonMode::ImpliedFree => {
                            return Ok(Some((col_slot, SingletonMode::ImpliedFree)));
                        }
                        SingletonMode::BoundToRange => best_bound = Some(col_slot),
                    }
                }
            }

            Ok(best_bound.map(|col| (col, SingletonMode::BoundToRange)))
        }

        // Screen sorted `(obj_hit, live_degree, col_slot)` candidates for exact implied-freeness,
        // fill-in cap, and exact overflow guards while stepping `pace` on every incidence list,
        // simulated row, and objective lookup.
        fn select_pivot(
            working: &mut working::Working,
            row_slot: u32,
            (eff_rhs, live): (i128, &[(u32, i64)]),
            candidates: &[PivotCandidate],
            limit: u64,
            ctrl: &mut budget::YieldController,
            pace: &mut job::Pace,
        ) -> Result<Option<u32>, job::Verdict> {
            for &PivotCandidate {
                col_slot,
                coeff: a_k,
                ..
            } in candidates
            {
                if working.entries() >= limit || !ctrl.status().allows_more() {
                    return Ok(None);
                }
                let Some(formula) = substitute::SubMath::build_implied_free(
                    eff_rhs,
                    live,
                    col_slot,
                    a_k,
                    working.boxes(),
                    working.opens(),
                    substitute::Limits::Enforced,
                ) else {
                    continue;
                };
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                let incident: Vec<u32> = working
                    .by_column()
                    .get(col_idx)
                    .map(|entries| entries.iter().map(|(r, _)| *r).collect())
                    .unwrap_or_default();
                let inc_len = u64::try_from(incident.len()).unwrap_or(u64::MAX);
                working.charge(inc_len);
                ctrl.charge_work(inc_len);
                let status = pace.step(tally::Tally::read(inc_len), inc_len.max(1));
                if status != job::Verdict::Go {
                    return Err(status);
                }
                let write_cap = ctrl.remaining_hard_budget().max(8_192);
                let mut est_write = 0_u64;
                let mut net_fill = 0_i64;
                let mut rows_ok = true;
                for other_slot in incident {
                    if working.entries() >= limit || !ctrl.status().allows_more() {
                        return Ok(None);
                    }
                    if other_slot == row_slot {
                        continue;
                    }
                    let Ok(other_idx) = usize::try_from(other_slot) else {
                        rows_ok = false;
                        break;
                    };
                    let Some((read, rewritten, row_write)) = ({
                        let Some(other) = working.rows().get(other_idx) else {
                            continue;
                        };
                        if other.liveness() != liveness::Liveness::Live {
                            continue;
                        }
                        if other.guard() != guard::Guard::Open {
                            rows_ok = false;
                            break;
                        }
                        let read = other.entries();
                        let rewritten = substitute::SubMath::substitute_into_row(
                            other.terms(),
                            other.lower(),
                            other.upper(),
                            working.boxes(),
                            working.opens(),
                            &formula,
                            substitute::Limits::Enforced,
                        );
                        let row_write = rewritten.as_ref().map_or(0, |rw| {
                            let mut w = read
                                .saturating_add(u64::try_from(rw.terms.len()).unwrap_or(u64::MAX));
                            let mut other_cols: Vec<u32> =
                                other.terms().iter().map(|&(c, _)| c).collect();
                            let mut rw_cols: Vec<u32> = rw.terms.iter().map(|&(c, _)| c).collect();
                            if !other_cols.is_sorted() {
                                other_cols.sort_unstable();
                            }
                            if !rw_cols.is_sorted() {
                                rw_cols.sort_unstable();
                            }
                            let inc_weight = |t_col: u32| -> u64 {
                                usize::try_from(t_col)
                                    .ok()
                                    .and_then(|t_idx| working.by_column().get(t_idx))
                                    .map_or(0, |t_inc| {
                                        u64::try_from(t_inc.len()).unwrap_or(u64::MAX)
                                    })
                            };
                            let (mut i, mut j) = (0_usize, 0_usize);
                            while i < other_cols.len() && j < rw_cols.len() {
                                match (other_cols.get(i), rw_cols.get(j)) {
                                    (Some(&oc), Some(&rc)) => match oc.cmp(&rc) {
                                        Ordering::Less => {
                                            w = w.saturating_add(inc_weight(oc));
                                            i = i.saturating_add(1);
                                        }
                                        Ordering::Greater => {
                                            w = w.saturating_add(inc_weight(rc));
                                            j = j.saturating_add(1);
                                        }
                                        Ordering::Equal => {
                                            i = i.saturating_add(1);
                                            j = j.saturating_add(1);
                                        }
                                    },
                                    _ => break,
                                }
                            }
                            while let Some(&oc) = other_cols.get(i) {
                                w = w.saturating_add(inc_weight(oc));
                                i = i.saturating_add(1);
                            }
                            while let Some(&rc) = rw_cols.get(j) {
                                w = w.saturating_add(inc_weight(rc));
                                j = j.saturating_add(1);
                            }
                            w
                        });
                        Some((read, rewritten, row_write))
                    }) else {
                        continue;
                    };
                    let rw_work = rewritten
                        .as_ref()
                        .map_or(0, |rw| u64::try_from(rw.terms.len()).unwrap_or(u64::MAX));
                    working.charge(read);
                    ctrl.charge_work(read.saturating_add(rw_work));
                    let status = pace.step(tally::Tally::read(read), read.max(1));
                    if status != job::Verdict::Go {
                        return Err(status);
                    }
                    let Some(rewritten) = rewritten else {
                        rows_ok = false;
                        break;
                    };
                    est_write = est_write.saturating_add(row_write);
                    if est_write > write_cap {
                        rows_ok = false;
                        break;
                    }
                    let Some(next_fill) = net_fill.checked_add(rewritten.net_fill) else {
                        rows_ok = false;
                        break;
                    };
                    net_fill = next_fill;
                }
                let max_fill = match live.len() <= substitute::MAX_LIVE_LEN {
                    true => substitute::MAX_FILL_IN,
                    false => 0,
                };
                if !rows_ok || net_fill > max_fill {
                    continue;
                }

                let mut objs_ok = true;
                let formula_charge =
                    1_u64.saturating_add(u64::try_from(formula.terms.len()).unwrap_or(u64::MAX));
                for obj_idx in 0..working.objectives().len() {
                    if working.entries() >= limit {
                        return Ok(None);
                    }
                    let (charge, ok) = {
                        let Some(obj) = working.objectives().get(obj_idx) else {
                            continue;
                        };
                        let obj_len = u64::try_from(obj.len()).unwrap_or(u64::MAX);
                        let log_cost = u64::from(obj_len.max(1).ilog2()).saturating_add(1);
                        if !obj.contains(col_slot) {
                            (log_cost, true)
                        } else if obj.guard() == objective::ObjectiveGuard::Pinned {
                            (log_cost, false)
                        } else {
                            let level_offsets = working
                                .objective_levels()
                                .get(obj_idx)
                                .map_or(&[][..], Vec::as_slice);
                            let ok = obj.can_substitute(
                                working.boxes(),
                                working.opens(),
                                &formula,
                                level_offsets,
                            );
                            (log_cost.saturating_mul(formula_charge), ok)
                        }
                    };
                    working.charge(charge);
                    ctrl.charge_work(charge);
                    let status = pace.step(tally::Tally::read(charge), charge.max(1));
                    if status != job::Verdict::Go {
                        return Err(status);
                    }
                    if !ok {
                        objs_ok = false;
                        break;
                    }
                }
                if objs_ok {
                    return Ok(Some(col_slot));
                }
            }

            Ok(None)
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::{column as engine_column, row as engine_row};

        use crate::invariant;
        use crate::model::{builder, column, level, row};
        use crate::presolve::{self, outcome, settings};
        use crate::space::hold;

        struct NoHolds;

        impl hold::HoldLowering for NoHolds {
            fn hold(
                &self,
                _level: level::Id,
                _value: i128,
            ) -> Result<hold::Effect, invariant::Error> {
                Ok(hold::Effect::new(Vec::new(), Vec::new()))
            }

            fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
                self.hold(level, value)
            }

            fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
                (Vec::new(), Vec::new())
            }
        }

        fn make_bounds(lo: i64, hi: i64) -> Result<engine_column::Bounds, &'static str> {
            engine_column::Bounds::new(lo, hi).map_err(|_| "invalid bounds")
        }

        #[test]
        fn objective_screening_limit_overflow_and_pinned() -> Result<(), &'static str> {
            let factor = 1_i64 << 23;
            let s = settings::Settings::strengthened();

            // 1. Exact Coefficient::LIMIT in objective is admitted via `can_substitute`.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(
                        make_bounds(-2 * factor, 2 * factor)?,
                        column::Integrality::Integer,
                    )
                    .map_err(|_| "col")?;
                let x1 = built
                    .column(make_bounds(-1, 1)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                let x2 = built
                    .column(make_bounds(0, 5)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                built
                    .row(
                        vec![(pivot, 1), (x1, -factor)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .map_err(|_| "row")?;
                built
                    .row(
                        vec![(pivot, 1), (x2, 1)],
                        engine_row::Range::AtMost(10),
                        row::Origin::Model(row::Tag::new(1)),
                    )
                    .map_err(|_| "row")?;
                let obj = built
                    .objective(vec![(pivot, factor), (x2, 1)])
                    .map_err(|_| "obj")?;
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .map_err(|_| "level")?;
                let problem = built.build();
                let outcome::Outcome::Reduced(reduced) =
                    presolve::Presolve::new(s).run(&problem, &NoHolds)
                else {
                    return Err("expected substitution at exact Coefficient::LIMIT");
                };
                assert_eq!(reduced.counts().substituted, 1);
            }

            // 2. One past Coefficient::LIMIT in objective is rejected by `can_substitute`.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(
                        make_bounds(-2 * factor, 2 * factor)?,
                        column::Integrality::Integer,
                    )
                    .map_err(|_| "col")?;
                let x1 = built
                    .column(make_bounds(-1, 1)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                let x2 = built
                    .column(make_bounds(0, 5)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                built
                    .row(
                        vec![(pivot, 1), (x1, -factor)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .map_err(|_| "row")?;
                built
                    .row(
                        vec![(pivot, 1), (x2, 1)],
                        engine_row::Range::AtMost(10),
                        row::Origin::Model(row::Tag::new(1)),
                    )
                    .map_err(|_| "row")?;
                let obj = built
                    .objective(vec![(pivot, factor + 1), (x2, 1)])
                    .map_err(|_| "obj")?;
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        None,
                        level::Position::Last,
                    ))
                    .map_err(|_| "level")?;
                let problem = built.build();
                let res = presolve::Presolve::new(s).run(&problem, &NoHolds);
                assert_eq!(res.counts().substituted, 0);
            }

            // 3. Pinned objective rejects substitution even when arithmetic fits.
            {
                let mut built = builder::Builder::new();
                let pivot = built
                    .column(make_bounds(-10, 10)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                let x1 = built
                    .column(make_bounds(-1, 1)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                let x2 = built
                    .column(make_bounds(0, 5)?, column::Integrality::Integer)
                    .map_err(|_| "col")?;
                built
                    .row(
                        vec![(pivot, 1), (x1, -2)],
                        engine_row::Range::Equal(0),
                        row::Origin::Model(row::Tag::new(0)),
                    )
                    .map_err(|_| "row")?;
                built
                    .row(
                        vec![(pivot, 1), (x2, 1)],
                        engine_row::Range::AtMost(10),
                        row::Origin::Model(row::Tag::new(1)),
                    )
                    .map_err(|_| "row")?;
                let lvl_row = built
                    .row(
                        vec![(pivot, 1), (x2, 1)],
                        engine_row::Range::AtMost(20),
                        row::Origin::Level(level::Id::new(0)),
                    )
                    .map_err(|_| "lvl row")?;
                let obj = built
                    .objective(vec![(pivot, 1), (x2, 1)])
                    .map_err(|_| "obj")?;
                built
                    .level(level::Level::new(
                        obj,
                        0,
                        Some(1),
                        level::Rule::Exact,
                        Some(lvl_row),
                        level::Position::Last,
                    ))
                    .map_err(|_| "level")?;
                let problem = built.build();
                let res = presolve::Presolve::new(s).run(&problem, &NoHolds);
                assert_eq!(res.counts().substituted, 0);
            }

            Ok(())
        }
    }
}

pub(crate) mod activity {
    use crate::model::{column, row};
    use crate::presolve::working::row::span;
    use crate::presolve::{implied, outcome, record, transaction, view};

    // The bounds each row given puts on its columns from its activity over the boxes: on each side,
    // the room the side leaves once every other column is at its best, divided by the column's
    // coefficient, an integer column's bound rounded inwards and a continuous one's outwards. A
    // singleton row's bound is the row itself, exact for an integer column and for a continuous one
    // whose side divides. Every bound holds at every point that meets the row.
    pub(crate) struct Activity;

    impl Activity {
        pub(crate) fn run(view: &view::Primal<'_>, rows: &[u32]) -> Vec<transaction::Transaction> {
            rows.iter()
                .filter_map(|slot| {
                    let listed = view.row(*slot)?;
                    let id = row::Id::new(*slot);
                    let span = span::Span::over(listed.terms(), view.boxes(), view.opens())?;
                    if !span.narrows(listed.lower(), listed.upper()) {
                        return None;
                    }
                    let changes: Vec<transaction::Change> = listed
                        .terms()
                        .iter()
                        .flat_map(|(column, a)| {
                            let sides = (listed.lower(), listed.upper());
                            Activity::term(view, id, &span, sides, *column, *a)
                                .into_iter()
                                .flatten()
                        })
                        .collect();

                    Some(transaction::Transaction::new(
                        vec![transaction::Condition::Live(id)],
                        changes,
                        listed.entries().saturating_mul(2),
                    ))
                })
                .collect()
        }

        // The bounds the row's sides put on one column, where they narrow its box. A free side has no
        // value to pass, so only a bound past the other side, where that one is a bound, proves the
        // row unreachable; a bound on a free side within the magnitude limit is the side's own from
        // then on.
        fn term(
            view: &view::Primal<'_>,
            row: row::Id,
            span: &span::Span,
            sides: (Option<i128>, Option<i128>),
            column: u32,
            a: i64,
        ) -> [Option<transaction::Change>; 2] {
            let Some(listed) = usize::try_from(column)
                .ok()
                .and_then(|slot| view.boxes().get(slot))
            else {
                return [None, None];
            };
            let free = view.open(column);
            if listed.lower() == listed.upper() && !free.any() {
                return [None, None];
            }
            let derived =
                implied::Implied::of(span, sides, a, (*listed, free), view.integrality(column));
            let id = column::Id::new(column);
            let (box_lower, box_upper) = (i128::from(listed.lower()), i128::from(listed.upper()));
            let limit = i128::from(milp_simplex::column::Bounds::LIMIT);
            let tighten = |side, value: i128| {
                Some(transaction::Change::Tighten {
                    column: id,
                    side,
                    value: i64::try_from(value).ok()?,
                    row,
                })
            };

            derived.map(|derived| {
                let (side, value) = derived?;
                match side {
                    record::Side::Upper if !free.lower && value < box_lower => {
                        Some(transaction::Change::Infeasible(
                            outcome::Contradiction::Column { column: id, row },
                        ))
                    }
                    record::Side::Lower if !free.upper && value > box_upper => {
                        Some(transaction::Change::Infeasible(
                            outcome::Contradiction::Column { column: id, row },
                        ))
                    }
                    _ if free.any() && value.abs() > limit => None,
                    record::Side::Upper if free.upper || value < box_upper => tighten(side, value),
                    record::Side::Lower if free.lower || value > box_lower => tighten(side, value),
                    record::Side::Upper | record::Side::Lower => None,
                }
            })
        }
    }
}

pub(crate) mod clean {
    use crate::model::row;
    use crate::presolve::protected::guard;
    use crate::presolve::working::row::span;
    use crate::presolve::{outcome, record, transaction, view};

    // The rows given that no point of the boxes meets, which prove the problem has no point, and the
    // removable rows every point of the boxes meets, an empty row or one whose columns are all fixed
    // among them. Also drops a redundant single side on strict `Between` rows (`lower < upper`)
    // whenever active bounds already satisfy that side. A row whose activity passes i128 is left as
    // it is, and a side a free side reaches without bound is neither missed nor met by the boxes alone.
    pub(crate) struct Clean;

    impl Clean {
        pub(crate) fn run(view: &view::Primal<'_>, rows: &[u32]) -> Vec<transaction::Transaction> {
            rows.iter()
                .filter_map(|slot| {
                    let listed = view.row(*slot)?;
                    let read = listed.entries();
                    let id = row::Id::new(*slot);
                    let change = match span::Span::over(listed.terms(), view.boxes(), view.opens())
                    {
                        Some(span) if span.misses(listed.lower(), listed.upper()) => Some(
                            transaction::Change::Infeasible(outcome::Contradiction::Row(id)),
                        ),
                        Some(span)
                            if listed.guard() == guard::Guard::Open
                                && span.within(listed.lower(), listed.upper()) =>
                        {
                            Some(transaction::Change::Remove(id))
                        }
                        Some(span) if listed.guard() == guard::Guard::Open => {
                            match (listed.lower(), listed.upper()) {
                                (Some(lo), Some(hi)) if lo < hi => {
                                    if span.open().0 == 0 && span.least() >= lo {
                                        Some(transaction::Change::DropSide {
                                            row: id,
                                            side: record::Side::Lower,
                                        })
                                    } else if span.open().1 == 0 && span.most() <= hi {
                                        Some(transaction::Change::DropSide {
                                            row: id,
                                            side: record::Side::Upper,
                                        })
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        }
                        Some(_) | None => None,
                    };

                    Some(transaction::Transaction::new(
                        vec![transaction::Condition::Live(id)],
                        change.into_iter().collect(),
                        read,
                    ))
                })
                .collect()
        }
    }
}

pub(crate) mod empty {
    use crate::model::column;
    use crate::presolve::protected::guard;
    use crate::presolve::working::reshape::cost;
    use crate::presolve::{transaction, view};

    // Each column that meets no standing row, is not protected and ranks nothing (no objective term
    // and no tie entry): any value of its box gives every point the same values, so it is given the
    // value of its box nearest zero. A column some objective names is left for a reduction that may
    // read the costs, and a column with a free side keeps it: it is given no value.
    pub(crate) struct Empty;

    impl Empty {
        pub(crate) fn run(view: &view::Primal<'_>) -> Vec<transaction::Transaction> {
            (0..view.columns())
                .filter_map(|slot| {
                    let listed = view.boxes().get(usize::try_from(slot).ok()?)?;
                    let locks = view.locks(slot);
                    let free = locks.up() == 0
                        && locks.down() == 0
                        && view.guard(slot) == guard::Guard::Open
                        && view.cost(slot) == cost::Cost::Free
                        && !view.substituted(slot)
                        && !view.open(slot).any()
                        && listed.lower() < listed.upper();
                    if !free {
                        return None;
                    }
                    let value = 0_i64.clamp(listed.lower(), listed.upper());
                    let id = column::Id::new(slot);

                    Some(transaction::Transaction::new(
                        vec![transaction::Condition::Empty(id)],
                        vec![transaction::Change::Choose { column: id, value }],
                        1,
                    ))
                })
                .collect()
        }
    }
}

pub(crate) mod gate {
    use milp_simplex::column;

    use crate::presolve::protected::guard;
    use crate::presolve::view::{bearing, ranked};
    use crate::presolve::working::row::open;

    // A column's own gate row: a removable row with only an upper side whose columns not at one
    // value are the column, with a positive coefficient `a`, and one integer gate with a negative
    // coefficient `-m`; with the gate at its lower bound the row holds the column at 0, its own lower
    // bound, exactly, and with the gate one higher every value of the column's box meets it. So the
    // row says only that the column is 0 while the gate is at its lower bound, and two columns behind
    // one gate differ on such rows in nothing a point can tell.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Gate {
        pub(crate) row: u32,
        pub(crate) gate: u32,
        pub(crate) a: i64,
        pub(crate) m: i64,
    }

    impl Gate {
        // The column's own gate rows in row order, with the entries read.
        pub(crate) fn of(view: &ranked::Ranked<'_>, column: u32) -> (Vec<Gate>, u64) {
            let mut read = 0_u64;
            let gates = view
                .rows_of(column)
                .iter()
                .filter_map(|(slot, a)| {
                    read = read.saturating_add(1);
                    let bearing = view.bearing_of(*slot)?;
                    let gate = match bearing.pair? {
                        (one, other) if one == column => other,
                        (one, other) if other == column => one,
                        _ => return None,
                    };
                    let listed = view.row(*slot)?;
                    if view.open(gate).any() {
                        return None;
                    }
                    let (_, m) = listed.terms().iter().find(|(held, _)| *held == gate)?;
                    let shaped = Gate::closes(
                        (*a, *m),
                        (view.bounds(column)?, view.bounds(gate)?),
                        view.integer(gate),
                        (listed.guard(), (listed.lower(), listed.upper())),
                        bearing.constant,
                    );

                    shaped.then_some(Gate {
                        row: *slot,
                        gate,
                        a: *a,
                        m: *m,
                    })
                })
                .collect();

            (gates, read)
        }

        // Whether a removable row with only an upper side, whose columns not at one value are the
        // column with coefficient `a` and an integer gate with `m`, is the column's own gate row:
        // the gate at its lower bound holds the column at 0, its own lower bound, and one higher
        // leaves its whole box.
        pub(crate) fn closes(
            (a, m): (i64, i64),
            (own, at): (column::Bounds, column::Bounds),
            integer: bool,
            (guard, (lower, upper)): (guard::Guard, (Option<i128>, Option<i128>)),
            constant: i128,
        ) -> bool {
            let Some(upper) = upper.and_then(|upper| upper.checked_sub(constant)) else {
                return false;
            };
            let Some(closed) = i128::from(m).checked_mul(i128::from(at.lower())) else {
                return false;
            };

            guard == guard::Guard::Open
                && lower.is_none()
                && a > 0
                && m < 0
                && integer
                && own.lower() == 0
                && upper == closed
                && i128::from(a) * i128::from(own.upper()) <= -i128::from(m)
        }

        // The column's own gate row at this row of it, as `Gate::of` reads it, over the bearings, sides
        // and guards of every row, the row's terms and every column's box and integrality.
        pub(crate) fn at(
            column: u32,
            (row, a): (u32, i64),
            (bearings, sides, guards): (
                &[bearing::Bearing],
                &[(Option<i128>, Option<i128>)],
                &[guard::Guard],
            ),
            terms: &[(u32, i64)],
            (boxes, opens, integer): (&[column::Bounds], &[open::Open], &[bool]),
        ) -> Option<Gate> {
            let at = usize::try_from(row).ok()?;
            let found = bearings.get(at)?;
            let other = match found.pair? {
                (one, other) if one == column => other,
                (one, other) if other == column => one,
                _ => return None,
            };
            let other_idx = usize::try_from(other).ok()?;
            if open::Open::at(opens, other_idx).any() {
                return None;
            }
            let (_, m) = terms.iter().find(|(held, _)| *held == other)?;
            let shaped = Gate::closes(
                (a, *m),
                (
                    *boxes.get(usize::try_from(column).ok()?)?,
                    *boxes.get(other_idx)?,
                ),
                *integer.get(other_idx)?,
                (*guards.get(at)?, *sides.get(at)?),
                found.constant,
            );

            shaped.then_some(Gate {
                row,
                gate: other,
                a,
                m: *m,
            })
        }
    }
}

pub(crate) mod gcd {
    use crate::model::row;
    use crate::presolve::protected::guard;
    use crate::presolve::working::strengthen;
    use crate::presolve::{outcome, transaction, view};

    // Exact GCD division and integer RHS rounding on live `Guard::Open` rows whose unfixed terms are
    // all integer columns. Fixed columns are folded into the sides first; if the GCD of the live
    // coefficients exceeds 1, dividing and tightening `lower` upward / `upper` downward either yields
    // an equivalent tighter row or proves exact infeasibility when `lower' > upper'`.
    pub(crate) struct Gcd;

    impl Gcd {
        pub(crate) fn run(
            view: &view::Primal<'_>,
            rows: &[u32],
        ) -> (Vec<transaction::Transaction>, u64) {
            let mut transactions = Vec::new();
            let mut scanned = 0_u64;
            for &slot in rows {
                let Some(listed) = view.row(slot) else {
                    continue;
                };
                if listed.guard() != guard::Guard::Open {
                    continue;
                }
                let read = listed.entries();
                scanned = scanned.saturating_add(read);
                let Some(divisor) = strengthen::RowMath::row_gcd(
                    listed.terms(),
                    listed.lower(),
                    listed.upper(),
                    view.boxes(),
                    view.opens(),
                    view.integrality_slice(),
                ) else {
                    continue;
                };
                scanned = scanned.saturating_add(read);
                let id = row::Id::new(slot);
                let proposal = match strengthen::RowMath::apply_scale(
                    listed.terms(),
                    listed.lower(),
                    listed.upper(),
                    view.boxes(),
                    view.opens(),
                    view.integrality_slice(),
                    divisor,
                ) {
                    strengthen::ScaleResult::Scaled { .. } => {
                        transaction::Change::ScaleRow { row: id, divisor }
                    }
                    strengthen::ScaleResult::Infeasible => {
                        transaction::Change::Infeasible(outcome::Contradiction::RowDivisor {
                            row: id,
                            divisor,
                        })
                    }
                    strengthen::ScaleResult::Invalid => continue,
                };

                transactions.push(transaction::Transaction::new(
                    vec![transaction::Condition::Live(id)],
                    vec![proposal],
                    0,
                ));
            }

            (transactions, scanned)
        }
    }
}

pub(crate) mod implied_int {
    use crate::model::{column, row};
    use crate::presolve::protected::guard;
    use crate::presolve::working::substitute;
    use crate::presolve::{transaction, view};

    // Detects live `Guard::Open` equality rows that mathematically force a single live continuous
    // column to take an integer value at every feasible point (all fixed columns are integer, and the
    // continuous column's coefficient magnitude divides both the folded effective RHS and every other
    // live integer term's coefficient). Runs before GCD, coefficient tightening, and parallel row
    // merging in each round so newly implied-integer columns immediately unlock integer strengthening.
    pub(crate) struct ImpliedInt;

    impl ImpliedInt {
        pub(crate) fn run(
            view: &view::Primal<'_>,
            rows: &[u32],
        ) -> (Vec<transaction::Transaction>, u64) {
            let mut transactions = Vec::new();
            let mut scanned = 0_u64;
            for &slot in rows {
                let Some(listed) = view.row(slot) else {
                    continue;
                };
                if listed.guard() != guard::Guard::Open {
                    continue;
                }
                if listed.lower().is_none() || listed.lower() != listed.upper() {
                    continue;
                }
                let read = listed.entries();
                scanned = scanned.saturating_add(read);
                let Some(col) = substitute::SubMath::detect_implied_integer(
                    listed.terms(),
                    listed.lower(),
                    listed.upper(),
                    view.boxes(),
                    view.opens(),
                    view.integrality_slice(),
                ) else {
                    continue;
                };
                let id = row::Id::new(slot);
                transactions.push(transaction::Transaction::new(
                    vec![transaction::Condition::Live(id)],
                    vec![transaction::Change::ImpliedInteger {
                        column: column::Id::new(col),
                        row: id,
                    }],
                    0,
                ));
            }

            (transactions, scanned)
        }
    }
}
