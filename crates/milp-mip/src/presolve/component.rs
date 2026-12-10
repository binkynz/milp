//! `O(N + M + nnz)` bipartite incidence-BFS connected-component decomposition.
//!
//! Partitions active unfixed columns, live linear constraints, live native
//! indicators, and live native cardinalities into independent coupled blocks
//! deterministically without touching or merging via already-fixed columns.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::clock;

use super::working;

/// One disconnected connected component of unfixed variables and live constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Component {
    /// Sorted participating original column slots.
    pub cols: Vec<u32>,
    /// Sorted live `WorkingRow` indices in this block.
    pub rows: Vec<usize>,
    /// Sorted live `WorkingIndicator` indices in this block.
    pub indicators: Vec<usize>,
    /// Sorted live `WorkingCardinality` indices in this block.
    pub cardinalities: Vec<usize>,
}

/// Complete connected-component decomposition of a [`working::Working`] matrix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decomposition {
    /// Independent connected blocks sorted by their minimum column slot.
    pub components: Vec<Component>,
}

#[derive(Clone, Copy)]
enum BfsNode {
    Col(usize),
    Row(usize),
    Ind(usize),
    Card(usize),
}

/// Decomposes live unfixed columns and active constraints into disjoint connected blocks
/// in exact `O(N + M + nnz)` time and space.
#[must_use]
pub fn decompose(ws: &working::Working, clock: &mut clock::DetClock) -> Decomposition {
    let n_cols = ws.boxes.len();
    let n_rows = ws.rows.len();
    let n_inds = ws.indicators.len();
    let n_cards = ws.cardinalities.len();

    let mut vis_col = vec![false; n_cols];
    let mut vis_row = vec![false; n_rows];
    let mut vis_ind = vec![false; n_inds];
    let mut vis_card = vec![false; n_cards];

    let mut queue = Vec::new();
    let mut components = Vec::new();

    for start_col in 0..n_cols {
        if vis_col.get(start_col).copied().unwrap_or(true)
            || ws.eliminated.get(start_col).copied().unwrap_or(true)
        {
            continue;
        }
        let Ok(_) = u32::try_from(start_col) else {
            break;
        };
        if ws
            .fixed_value(u32::try_from(start_col).unwrap_or(u32::MAX))
            .is_some()
        {
            if let Some(f) = vis_col.get_mut(start_col) {
                *f = true;
            }
            continue;
        }

        if let Some(f) = vis_col.get_mut(start_col) {
            *f = true;
        }
        queue.clear();
        queue.push(BfsNode::Col(start_col));

        let mut cols = Vec::new();
        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        let mut head = 0_usize;

        while let Some(&node) = queue.get(head) {
            head = head.saturating_add(1);
            match node {
                BfsNode::Col(c_idx) => {
                    if let Ok(c_u32) = u32::try_from(c_idx) {
                        cols.push(c_u32);
                    }
                    if let Some(inc) = ws.row_inc.get(c_idx) {
                        for &r_idx in inc {
                            if !vis_row.get(r_idx).copied().unwrap_or(true)
                                && ws.rows.get(r_idx).is_some_and(|r| r.live)
                            {
                                if let Some(f) = vis_row.get_mut(r_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Row(r_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.ind_lit_inc.get(c_idx) {
                        for &i_idx in inc {
                            if !vis_ind.get(i_idx).copied().unwrap_or(true)
                                && ws.indicators.get(i_idx).is_some_and(|i| i.live)
                            {
                                if let Some(f) = vis_ind.get_mut(i_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Ind(i_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.ind_pay_inc.get(c_idx) {
                        for &i_idx in inc {
                            if !vis_ind.get(i_idx).copied().unwrap_or(true)
                                && ws.indicators.get(i_idx).is_some_and(|i| i.live)
                            {
                                if let Some(f) = vis_ind.get_mut(i_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Ind(i_idx));
                            }
                        }
                    }
                    if let Some(inc) = ws.card_inc.get(c_idx) {
                        for &k_idx in inc {
                            if !vis_card.get(k_idx).copied().unwrap_or(true)
                                && ws.cardinalities.get(k_idx).is_some_and(|k| k.live)
                            {
                                if let Some(f) = vis_card.get_mut(k_idx) {
                                    *f = true;
                                }
                                queue.push(BfsNode::Card(k_idx));
                            }
                        }
                    }
                }
                BfsNode::Row(r_idx) => {
                    rows.push(r_idx);
                    if let Some(row) = ws.rows.get(r_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
                        );
                        for &(s, _) in &row.terms {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
                BfsNode::Ind(i_idx) => {
                    indicators.push(i_idx);
                    if let Some(ind) = ws.indicators.get(i_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(ind.terms.len().saturating_add(1)).unwrap_or(u64::MAX),
                        );
                        enqueue_col(ws, ind.literal as usize, &mut vis_col, &mut queue);
                        for &(s, _) in &ind.terms {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
                BfsNode::Card(k_idx) => {
                    cardinalities.push(k_idx);
                    if let Some(card) = ws.cardinalities.get(k_idx) {
                        clock.record(
                            clock::CounterFamily::Detection,
                            u64::try_from(card.columns.len()).unwrap_or(u64::MAX),
                        );
                        for &s in &card.columns {
                            enqueue_col(ws, s as usize, &mut vis_col, &mut queue);
                        }
                    }
                }
            }
        }

        cols.sort_unstable();
        rows.sort_unstable();
        indicators.sort_unstable();
        cardinalities.sort_unstable();
        components.push(Component {
            cols,
            rows,
            indicators,
            cardinalities,
        });
    }

    Decomposition { components }
}

fn enqueue_col(
    ws: &working::Working,
    c_idx: usize,
    vis_col: &mut [bool],
    queue: &mut Vec<BfsNode>,
) {
    if vis_col.get(c_idx).copied().unwrap_or(true)
        || ws.eliminated.get(c_idx).copied().unwrap_or(true)
    {
        return;
    }
    if let Ok(c_u32) = u32::try_from(c_idx)
        && ws.fixed_value(c_u32).is_some()
    {
        if let Some(f) = vis_col.get_mut(c_idx) {
            *f = true;
        }
        return;
    }
    if let Some(f) = vis_col.get_mut(c_idx) {
        *f = true;
    }
    queue.push(BfsNode::Col(c_idx));
}
