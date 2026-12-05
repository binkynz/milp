//! Independent verification and minimal dependency-chain extraction for presolve infeasibility proofs.

mod chain {
    //! Extract the dependency chain of presolve records leading to a contradiction, because infeasibility proofs should rest only on the steps that derived them.

    use std::collections::BTreeMap;

    use crate::model::problem;
    use crate::presolve::{outcome, record};

    // Traces per-bound, per-integrality, and per-row dependencies across presolve records (including
    // row rewrites and equality substitutions) and returns the subsequence needed to replay
    // `contradiction`, in original record order.
    pub(crate) struct Chain;

    impl Chain {
        pub(crate) fn extract(
            problem: &problem::MipProblem,
            records: &[record::Record],
            contradiction: outcome::Contradiction,
        ) -> Vec<record::Record> {
            let mut row_cols: Vec<Vec<u32>> = problem
                .rows()
                .iter()
                .map(|(_, listed)| {
                    let mut cols: Vec<u32> = listed.terms().iter().map(|(c, _)| c.get()).collect();
                    cols.sort_unstable();
                    cols.dedup();
                    cols
                })
                .collect();
            let mut ever_in_col: Vec<Vec<u32>> = vec![Vec::new(); problem.columns().len()];
            for (row_slot, cols) in (0_u32..).zip(&row_cols) {
                for &col_slot in cols {
                    if let Ok(idx) = usize::try_from(col_slot)
                        && let Some(rows) = ever_in_col.get_mut(idx)
                    {
                        rows.push(row_slot);
                    }
                }
            }
            let mut row_live = vec![true; row_cols.len()];
            let mut at: BTreeMap<(u32, record::Side), usize> = BTreeMap::new();
            let mut int_at: BTreeMap<u32, usize> = BTreeMap::new();
            let mut row_at: BTreeMap<u32, usize> = BTreeMap::new();
            let mut deps: Vec<Vec<usize>> = vec![Vec::new(); records.len()];

            for (position, listed) in records.iter().enumerate() {
                match *listed {
                    record::Record::Tightened {
                        column, side, row, ..
                    } => {
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_row(
                                row.get(),
                                Some(column.get()),
                                &row_cols,
                                &at,
                                &int_at,
                                &row_at,
                            );
                        }
                        at.insert((column.get(), side), position);
                    }
                    record::Record::CliqueTightened {
                        column,
                        side,
                        row,
                        witness,
                        ..
                    } => {
                        let graph = ComponentGraph {
                            row_cols: &row_cols,
                            ever_in_col: &ever_in_col,
                            row_live: &row_live,
                        };
                        let state = DepState {
                            at: &at,
                            int_at: &int_at,
                            row_at: &row_at,
                        };
                        let mut d = reads_row(
                            row.get(),
                            Some(column.get()),
                            &row_cols,
                            &at,
                            &int_at,
                            &row_at,
                        );
                        d.extend(reads_clique_witness(
                            row.get(),
                            Some(column.get()),
                            witness,
                            &graph,
                            &state,
                        ));
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        at.insert((column.get(), side), position);
                    }
                    record::Record::ProbedTightened {
                        column,
                        side,
                        probe,
                        ..
                    } => {
                        let graph = ComponentGraph {
                            row_cols: &row_cols,
                            ever_in_col: &ever_in_col,
                            row_live: &row_live,
                        };
                        let state = DepState {
                            at: &at,
                            int_at: &int_at,
                            row_at: &row_at,
                        };
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_probe_component(
                                probe.get(),
                                Some(column.get()),
                                &graph,
                                &state,
                            );
                        }
                        at.insert((column.get(), side), position);
                    }
                    record::Record::Fixed {
                        column,
                        fixing: record::Fixing::Probed,
                        ..
                    } => {
                        let graph = ComponentGraph {
                            row_cols: &row_cols,
                            ever_in_col: &ever_in_col,
                            row_live: &row_live,
                        };
                        let state = DepState {
                            at: &at,
                            int_at: &int_at,
                            row_at: &row_at,
                        };
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_probe_component(column.get(), None, &graph, &state);
                        }
                        at.insert((column.get(), record::Side::Lower), position);
                        at.insert((column.get(), record::Side::Upper), position);
                    }
                    record::Record::Fixed {
                        column,
                        fixing: record::Fixing::Chosen,
                        ..
                    } => {
                        at.insert((column.get(), record::Side::Lower), position);
                        at.insert((column.get(), record::Side::Upper), position);
                    }
                    record::Record::RowRemoved { row } => {
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        }
                        row_at.insert(row.get(), position);
                        if let Some(flag) = row_live.get_mut(row.slot()) {
                            *flag = false;
                        }
                    }
                    record::Record::CliqueSubsumedRemoved { row, by } => {
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        d.extend(reads_row(by.get(), None, &row_cols, &at, &int_at, &row_at));
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        row_at.insert(row.get(), position);
                        if let Some(flag) = row_live.get_mut(row.slot()) {
                            *flag = false;
                        }
                    }
                    record::Record::CliqueRowRemoved { row }
                    | record::Record::CliqueSideDropped { row, .. } => {
                        let graph = ComponentGraph {
                            row_cols: &row_cols,
                            ever_in_col: &ever_in_col,
                            row_live: &row_live,
                        };
                        let state = DepState {
                            at: &at,
                            int_at: &int_at,
                            row_at: &row_at,
                        };
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        if let Some(seeds) = row_cols.get(row.slot()) {
                            for &seed in seeds {
                                d.extend(reads_probe_component(seed, None, &graph, &state));
                            }
                        }
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        row_at.insert(row.get(), position);
                        if matches!(listed, record::Record::CliqueRowRemoved { .. })
                            && let Some(flag) = row_live.get_mut(row.slot())
                        {
                            *flag = false;
                        }
                    }
                    record::Record::RowScaled { row, .. }
                    | record::Record::SideDropped { row, .. }
                    | record::Record::CoefficientTightened { row, .. } => {
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        }
                        row_at.insert(row.get(), position);
                    }
                    record::Record::CliqueCoefficientTightened {
                        row,
                        column,
                        witness,
                        ..
                    } => {
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        match witness {
                            Some(w) => {
                                d.extend(reads_row(
                                    w.get(),
                                    None,
                                    &row_cols,
                                    &at,
                                    &int_at,
                                    &row_at,
                                ));
                            }
                            None => {
                                let graph = ComponentGraph {
                                    row_cols: &row_cols,
                                    ever_in_col: &ever_in_col,
                                    row_live: &row_live,
                                };
                                let state = DepState {
                                    at: &at,
                                    int_at: &int_at,
                                    row_at: &row_at,
                                };
                                let seeds: Vec<u32> = row_cols
                                    .get(row.slot())
                                    .cloned()
                                    .unwrap_or_else(|| vec![column.get()]);
                                for seed in seeds {
                                    d.extend(reads_probe_component(seed, None, &graph, &state));
                                }
                            }
                        }
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        row_at.insert(row.get(), position);
                    }
                    record::Record::ProbedCoefficientTightened {
                        row, column, probe, ..
                    } => {
                        let graph = ComponentGraph {
                            row_cols: &row_cols,
                            ever_in_col: &ever_in_col,
                            row_live: &row_live,
                        };
                        let state = DepState {
                            at: &at,
                            int_at: &int_at,
                            row_at: &row_at,
                        };
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        d.extend(reads_probe_component(
                            probe.get(),
                            Some(column.get()),
                            &graph,
                            &state,
                        ));
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        row_at.insert(row.get(), position);
                    }
                    record::Record::RowMerged { row, into } => {
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        d.extend(reads_row(
                            into.get(),
                            None,
                            &row_cols,
                            &at,
                            &int_at,
                            &row_at,
                        ));
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        row_at.insert(into.get(), position);
                        row_at.insert(row.get(), position);
                        if let Some(flag) = row_live.get_mut(row.slot()) {
                            *flag = false;
                        }
                    }
                    record::Record::ImpliedInteger { column, row } => {
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        }
                        int_at.insert(column.get(), position);
                    }
                    record::Record::Substituted { column, row } => {
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        let touched: Vec<u32> =
                            ever_in_col.get(column.slot()).cloned().unwrap_or_default();
                        for &other_row in &touched {
                            if other_row == row.get() {
                                continue;
                            }
                            if let Some(&prev) = row_at.get(&other_row) {
                                d.push(prev);
                            }
                        }
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        let introduced: Vec<u32> = row_cols
                            .get(row.slot())
                            .map(|cols| {
                                cols.iter()
                                    .copied()
                                    .filter(|&c| c != column.get())
                                    .collect()
                            })
                            .unwrap_or_default();
                        for other_row in touched {
                            if other_row == row.get() {
                                continue;
                            }
                            let Ok(other_idx) = usize::try_from(other_row) else {
                                continue;
                            };
                            if !row_live.get(other_idx).copied().unwrap_or(false) {
                                continue;
                            }
                            let Some(cols) = row_cols.get_mut(other_idx) else {
                                continue;
                            };
                            if cols.binary_search(&column.get()).is_err() {
                                continue;
                            }
                            cols.retain(|&c| c != column.get());
                            cols.extend_from_slice(&introduced);
                            cols.sort_unstable();
                            cols.dedup();
                            for &c in &introduced {
                                if let Ok(c_idx) = usize::try_from(c)
                                    && let Some(list) = ever_in_col.get_mut(c_idx)
                                    && !list.contains(&other_row)
                                {
                                    list.push(other_row);
                                }
                            }
                            row_at.insert(other_row, position);
                        }
                        row_at.insert(row.get(), position);
                        if let Some(flag) = row_live.get_mut(row.slot()) {
                            *flag = false;
                        }
                    }
                    record::Record::BoundSubstituted { column, row } => {
                        let mut d = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                        let touched: Vec<u32> =
                            ever_in_col.get(column.slot()).cloned().unwrap_or_default();
                        for &other_row in &touched {
                            if other_row == row.get() {
                                continue;
                            }
                            if let Some(&prev) = row_at.get(&other_row) {
                                d.push(prev);
                            }
                        }
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        if let Some(cols) = row_cols.get_mut(row.slot()) {
                            cols.retain(|&c| c != column.get());
                        }
                        row_at.insert(row.get(), position);
                    }
                    record::Record::ProbedSubstituted { column, target, .. } => {
                        let mut d = {
                            let graph = ComponentGraph {
                                row_cols: &row_cols,
                                ever_in_col: &ever_in_col,
                                row_live: &row_live,
                            };
                            let state = DepState {
                                at: &at,
                                int_at: &int_at,
                                row_at: &row_at,
                            };
                            reads_probe_component(target.get(), Some(column.get()), &graph, &state)
                        };
                        let touched: Vec<u32> =
                            ever_in_col.get(column.slot()).cloned().unwrap_or_default();
                        for &other_row in &touched {
                            if let Some(&prev) = row_at.get(&other_row) {
                                d.push(prev);
                            }
                        }
                        if let Some(slot) = deps.get_mut(position) {
                            *slot = d;
                        }
                        for other_row in touched {
                            let Ok(other_idx) = usize::try_from(other_row) else {
                                continue;
                            };
                            if !row_live.get(other_idx).copied().unwrap_or(false) {
                                continue;
                            }
                            let Some(cols) = row_cols.get_mut(other_idx) else {
                                continue;
                            };
                            if cols.binary_search(&column.get()).is_err() {
                                continue;
                            }
                            cols.retain(|&c| c != column.get());
                            cols.push(target.get());
                            cols.sort_unstable();
                            cols.dedup();
                            if let Some(list) = ever_in_col.get_mut(target.slot())
                                && !list.contains(&other_row)
                            {
                                list.push(other_row);
                            }
                            row_at.insert(other_row, position);
                        }
                    }
                    record::Record::Fixed { .. }
                    | record::Record::Merged { .. }
                    | record::Record::Joined { .. } => {}
                }
            }

            let mut open = match contradiction {
                outcome::Contradiction::Row(row)
                | outcome::Contradiction::RowDivisor { row, .. } => {
                    reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at)
                }
                outcome::Contradiction::CliqueRow { row, witness } => {
                    let graph = ComponentGraph {
                        row_cols: &row_cols,
                        ever_in_col: &ever_in_col,
                        row_live: &row_live,
                    };
                    let state = DepState {
                        at: &at,
                        int_at: &int_at,
                        row_at: &row_at,
                    };
                    let mut reached = reads_row(row.get(), None, &row_cols, &at, &int_at, &row_at);
                    reached.extend(reads_clique_witness(
                        row.get(),
                        None,
                        witness,
                        &graph,
                        &state,
                    ));
                    reached
                }
                outcome::Contradiction::Column { column, row } => {
                    let mut reached = reads_row(
                        row.get(),
                        Some(column.get()),
                        &row_cols,
                        &at,
                        &int_at,
                        &row_at,
                    );
                    if let Some(&p) = int_at.get(&column.get()) {
                        reached.push(p);
                    }
                    for side in [record::Side::Lower, record::Side::Upper] {
                        if let Some(&p) = at.get(&(column.get(), side)) {
                            reached.push(p);
                        }
                    }
                    reached
                }
                outcome::Contradiction::CliqueColumn {
                    column,
                    row,
                    witness,
                } => {
                    let graph = ComponentGraph {
                        row_cols: &row_cols,
                        ever_in_col: &ever_in_col,
                        row_live: &row_live,
                    };
                    let state = DepState {
                        at: &at,
                        int_at: &int_at,
                        row_at: &row_at,
                    };
                    let mut reached = reads_row(
                        row.get(),
                        Some(column.get()),
                        &row_cols,
                        &at,
                        &int_at,
                        &row_at,
                    );
                    if let Some(&p) = int_at.get(&column.get()) {
                        reached.push(p);
                    }
                    for side in [record::Side::Lower, record::Side::Upper] {
                        if let Some(&p) = at.get(&(column.get(), side)) {
                            reached.push(p);
                        }
                    }
                    reached.extend(reads_clique_witness(
                        row.get(),
                        Some(column.get()),
                        witness,
                        &graph,
                        &state,
                    ));
                    reached
                }
                outcome::Contradiction::ParallelRows { first, second } => {
                    let mut reached =
                        reads_row(first.get(), None, &row_cols, &at, &int_at, &row_at);
                    reached.extend(reads_row(
                        second.get(),
                        None,
                        &row_cols,
                        &at,
                        &int_at,
                        &row_at,
                    ));
                    reached
                }
            };
            let mut needed = vec![false; records.len()];
            while let Some(position) = open.pop() {
                let Some(mark) = needed.get_mut(position) else {
                    continue;
                };
                if *mark {
                    continue;
                }
                *mark = true;
                if let Some(step_deps) = deps.get(position) {
                    open.extend(step_deps.iter().copied());
                }
            }

            records
                .iter()
                .zip(needed)
                .filter(|(_, mark)| *mark)
                .map(|(listed, _)| *listed)
                .collect()
        }
    }

    fn reads_clique_witness(
        row_slot: u32,
        fallback_col: Option<u32>,
        witness: Option<crate::model::row::Id>,
        graph: &ComponentGraph<'_>,
        state: &DepState<'_>,
    ) -> Vec<usize> {
        match witness {
            Some(w) => reads_row(
                w.get(),
                None,
                graph.row_cols,
                state.at,
                state.int_at,
                state.row_at,
            ),
            None => {
                let mut out = Vec::new();
                if let Ok(idx) = usize::try_from(row_slot)
                    && let Some(seeds) = graph.row_cols.get(idx)
                {
                    for &seed in seeds {
                        out.extend(reads_probe_component(seed, None, graph, state));
                    }
                } else if let Some(col) = fallback_col {
                    out.extend(reads_probe_component(col, None, graph, state));
                }
                out
            }
        }
    }

    fn reads_row(
        row_slot: u32,
        skip_box: Option<u32>,
        row_cols: &[Vec<u32>],
        at: &BTreeMap<(u32, record::Side), usize>,
        int_at: &BTreeMap<u32, usize>,
        row_at: &BTreeMap<u32, usize>,
    ) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(&prev) = row_at.get(&row_slot) {
            out.push(prev);
        }
        if let Ok(idx) = usize::try_from(row_slot)
            && let Some(cols) = row_cols.get(idx)
        {
            for &col in cols {
                if let Some(&p) = int_at.get(&col) {
                    out.push(p);
                }
                if Some(col) != skip_box {
                    for side in [record::Side::Lower, record::Side::Upper] {
                        if let Some(&p) = at.get(&(col, side)) {
                            out.push(p);
                        }
                    }
                }
            }
        }

        out
    }

    struct ComponentGraph<'a> {
        row_cols: &'a [Vec<u32>],
        ever_in_col: &'a [Vec<u32>],
        row_live: &'a [bool],
    }

    struct DepState<'a> {
        at: &'a BTreeMap<(u32, record::Side), usize>,
        int_at: &'a BTreeMap<u32, usize>,
        row_at: &'a BTreeMap<u32, usize>,
    }

    // Collect all bound, integrality, and live-row rewrite dependencies in the connected component
    // reachable from `probe_col` over currently live rows (plus `target_col` when specified).
    fn reads_probe_component(
        probe_col: u32,
        target_col: Option<u32>,
        graph: &ComponentGraph<'_>,
        state: &DepState<'_>,
    ) -> Vec<usize> {
        let mut visited_cols = vec![false; graph.ever_in_col.len()];
        let mut visited_rows = vec![false; graph.row_cols.len()];
        let mut queue = Vec::new();
        let mut out = Vec::new();
        let enqueue_col = |col: u32, visited: &mut [bool], q: &mut Vec<u32>| {
            if let Ok(idx) = usize::try_from(col)
                && let Some(flag) = visited.get_mut(idx)
                && !*flag
            {
                *flag = true;
                q.push(col);
            }
        };
        enqueue_col(probe_col, &mut visited_cols, &mut queue);
        if let Some(target) = target_col {
            enqueue_col(target, &mut visited_cols, &mut queue);
        }

        while let Some(col) = queue.pop() {
            if let Some(&p) = state.int_at.get(&col) {
                out.push(p);
            }
            for side in [record::Side::Lower, record::Side::Upper] {
                if let Some(&p) = state.at.get(&(col, side)) {
                    out.push(p);
                }
            }
            let Ok(col_idx) = usize::try_from(col) else {
                continue;
            };
            let Some(rows) = graph.ever_in_col.get(col_idx) else {
                continue;
            };
            for &row_slot in rows {
                let Ok(row_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let Some(row_flag) = visited_rows.get_mut(row_idx) else {
                    continue;
                };
                if *row_flag {
                    continue;
                }
                *row_flag = true;
                if let Some(&p) = state.row_at.get(&row_slot) {
                    out.push(p);
                }
                if !graph.row_live.get(row_idx).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(cols) = graph.row_cols.get(row_idx) {
                    for &other_col in cols {
                        enqueue_col(other_col, &mut visited_cols, &mut queue);
                    }
                }
            }
        }

        out
    }
}
mod probe {
    //! Verify probed bound tightenings and probed binary fixings against a lazily cached replay incidence matrix, because proof replay must remain independent of presolve state without rebuilding column incidence on every probe record.

    use std::ops::ControlFlow;

    use milp_simplex::column as engine_column;

    use crate::model::column;
    use crate::presolve::protected::guard;
    use crate::presolve::working::probe as working_probe;
    use crate::presolve::working::row::{self as working_row, liveness, open};
    use crate::presolve::working::substitute;
    use crate::presolve::{clique, record};

    #[derive(Clone, Debug)]
    pub(super) struct ReplayRow {
        pub(super) terms: Vec<(u32, i64)>,
        pub(super) lower: Option<i128>,
        pub(super) upper: Option<i128>,
        pub(super) liveness: liveness::Liveness,
        pub(super) guard: guard::Guard,
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) struct ProbedTightening {
        pub(super) column: column::Id,
        pub(super) side: record::Side,
        pub(super) value: i64,
        pub(super) probe: column::Id,
    }

    // Lazily built column-to-row incidence cache for replay probe verification; invalidated on any
    // record that removes or rewrites a live row.
    pub(super) struct IncidenceCache {
        by_column: Option<Vec<Vec<u32>>>,
    }

    impl IncidenceCache {
        pub(super) fn new() -> IncidenceCache {
            IncidenceCache { by_column: None }
        }

        pub(super) fn invalidate(&mut self) {
            self.by_column = None;
        }

        pub(super) fn matrix<'a>(
            &'a mut self,
            rows: &'a [ReplayRow],
            num_columns: usize,
        ) -> ReplayMatrix<'a> {
            let by_column = self.by_column.get_or_insert_with(|| {
                let mut buckets = vec![Vec::new(); num_columns];
                for (row_slot, listed) in (0_u32..).zip(rows) {
                    if listed.liveness != liveness::Liveness::Live
                        || listed.guard == guard::Guard::Aside
                    {
                        continue;
                    }
                    for &(col_slot, coeff) in &listed.terms {
                        if coeff == 0 {
                            continue;
                        }
                        if let Ok(idx) = usize::try_from(col_slot)
                            && let Some(bucket) = buckets.get_mut(idx)
                            && bucket.last().copied() != Some(row_slot)
                        {
                            bucket.push(row_slot);
                        }
                    }
                }

                buckets
            });

            ReplayMatrix { rows, by_column }
        }
    }

    // Lazily extracted clique table and row-derived implication graph for replay verification;
    // invalidated whenever rows or column bounds change.
    pub(super) struct CliqueCache {
        table: Option<clique::CliqueTable>,
        implications: Option<clique::ImplicationGraph>,
    }

    impl CliqueCache {
        pub(super) fn new() -> CliqueCache {
            CliqueCache {
                table: None,
                implications: None,
            }
        }

        pub(super) fn invalidate(&mut self) {
            self.table = None;
            self.implications = None;
        }

        pub(super) fn table(
            &mut self,
            rows: &[ReplayRow],
            columns: working_row::ColumnView<'_>,
        ) -> &clique::CliqueTable {
            self.table.get_or_insert_with(|| {
                let (extracted, _) = clique::CliqueTable::extract_with_limits(
                    columns.boxes.len(),
                    (0_u32..).zip(rows).filter_map(|(slot, listed)| {
                        (listed.liveness == liveness::Liveness::Live
                            && listed.guard != guard::Guard::Aside)
                            .then_some((
                                slot,
                                clique::RowSlice {
                                    terms: &listed.terms,
                                    lower: listed.lower,
                                    upper: listed.upper,
                                },
                            ))
                    }),
                    columns,
                    clique::Limits::Replay,
                );
                extracted
            })
        }

        pub(super) fn table_and_implications(
            &mut self,
            rows: &[ReplayRow],
            columns: working_row::ColumnView<'_>,
        ) -> (&clique::CliqueTable, &clique::ImplicationGraph) {
            let table = self.table.get_or_insert_with(|| {
                let (extracted, _) = clique::CliqueTable::extract_with_limits(
                    columns.boxes.len(),
                    (0_u32..).zip(rows).filter_map(|(slot, listed)| {
                        (listed.liveness == liveness::Liveness::Live
                            && listed.guard != guard::Guard::Aside)
                            .then_some((
                                slot,
                                clique::RowSlice {
                                    terms: &listed.terms,
                                    lower: listed.lower,
                                    upper: listed.upper,
                                },
                            ))
                    }),
                    columns,
                    clique::Limits::Replay,
                );
                extracted
            });
            let implications = self.implications.get_or_insert_with(|| {
                let mut graph = clique::ImplicationGraph::new_with_limits(
                    clique::ColumnScope::Uniform(columns.boxes.len()),
                    clique::Limits::Replay,
                );
                graph.populate_from_rows_with_limits(
                    (0_u32..).zip(rows).filter_map(|(slot, listed)| {
                        (listed.liveness == liveness::Liveness::Live
                            && listed.guard != guard::Guard::Aside)
                            .then_some((
                                slot,
                                clique::RowSlice {
                                    terms: &listed.terms,
                                    lower: listed.lower,
                                    upper: listed.upper,
                                },
                            ))
                    }),
                    table,
                    columns,
                    clique::Limits::Replay,
                );
                graph
            });

            (table, implications)
        }
    }

    // Verify a `Record::ProbedTightened` step independently by propagating all surviving probe
    // branches (or boundary shave when `column == probe`) under `Limits::Replay`, then applying
    // the narrowed finite bound on success.
    pub(super) fn verify_probed_tightened(
        rows: &[ReplayRow],
        (incidence, clique_cache): (&mut IncidenceCache, &mut CliqueCache),
        boxes: &mut [engine_column::Bounds],
        opens: &mut [open::Open],
        kinds: &[column::Integrality],
        tightening: ProbedTightening,
    ) -> bool {
        let ProbedTightening {
            column,
            side,
            value,
            probe,
        } = tightening;
        if value.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs() {
            return false;
        }
        let col_view = working_row::ColumnView {
            boxes,
            opens,
            kinds,
        };
        let Some(&current) = boxes.get(column.slot()) else {
            return false;
        };
        let free = open::Open::at(opens, column.slot());
        let strictly_narrows = match side {
            record::Side::Lower => free.lower || value > current.lower(),
            record::Side::Upper => free.upper || value < current.upper(),
        };
        if !strictly_narrows {
            return false;
        }
        let Ok(narrowed) = (match side {
            record::Side::Upper => engine_column::Bounds::new(current.lower(), value),
            record::Side::Lower => engine_column::Bounds::new(value, current.upper()),
        }) else {
            return false;
        };
        let matrix = incidence.matrix(rows, boxes.len());
        let (cliques, implications) = clique_cache.table_and_implications(rows, col_view);
        let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
        let branch_impls = (!implications.is_empty()).then_some(implications);

        if column == probe {
            if kinds.get(column.slot()) != Some(&column::Integrality::Integer)
                || free.any()
                || current.lower() >= current.upper()
            {
                return false;
            }
            let refuted_val = match side {
                record::Side::Lower if current.lower().checked_add(1) == Some(value) => {
                    current.lower()
                }
                record::Side::Upper if current.upper().checked_sub(1) == Some(value) => {
                    current.upper()
                }
                _ => return false,
            };
            let outcome = working_probe::ProbeMath::propagate_with_implications(
                &matrix,
                col_view,
                column.get(),
                refuted_val,
                working_probe::Limits::Replay,
                branch_cliques,
                branch_impls,
            );
            if !matches!(outcome, working_probe::BranchOutcome::Infeasible { .. }) {
                return false;
            }
        } else {
            if kinds.get(probe.slot()) != Some(&column::Integrality::Integer)
                || open::Open::at(opens, probe.slot()).any()
            {
                return false;
            }
            let Some(&probe_bounds) = boxes.get(probe.slot()) else {
                return false;
            };
            let Some(probe_span) =
                i128::from(probe_bounds.upper()).checked_sub(i128::from(probe_bounds.lower()))
            else {
                return false;
            };
            if probe_span <= 0 || probe_span > working_probe::MAX_INT_PROBE_SPAN {
                return false;
            }
            for branch_val in probe_bounds.lower()..=probe_bounds.upper() {
                let outcome = working_probe::ProbeMath::propagate_with_implications(
                    &matrix,
                    col_view,
                    probe.get(),
                    branch_val,
                    working_probe::Limits::Replay,
                    branch_cliques,
                    branch_impls,
                );
                if !working_probe::ProbeMath::branch_implies(
                    &outcome,
                    col_view,
                    column.get(),
                    side,
                    value,
                ) {
                    return false;
                }
            }
        }

        if let Some(slot) = boxes.get_mut(column.slot()) {
            *slot = narrowed;
        }
        if let Some(flags) = opens.get_mut(column.slot()) {
            match side {
                record::Side::Upper => flags.upper = false,
                record::Side::Lower => flags.lower = false,
            }
        }
        clique_cache.invalidate();

        true
    }

    // Verify a `Record::Fixed { fixing: Fixing::Probed, .. }` step independently by refuting all
    // other integer values in `[lower, upper]` under `Limits::Replay`, then fixing the column on
    // success.
    pub(super) fn verify_probed_fix(
        rows: &[ReplayRow],
        (incidence, clique_cache): (&mut IncidenceCache, &mut CliqueCache),
        boxes: &mut [engine_column::Bounds],
        opens: &[open::Open],
        kinds: &[column::Integrality],
        column: column::Id,
        value: i64,
    ) -> bool {
        if kinds.get(column.slot()) != Some(&column::Integrality::Integer)
            || open::Open::at(opens, column.slot()).any()
        {
            return false;
        }
        let Some(&current) = boxes.get(column.slot()) else {
            return false;
        };
        let Some(span) = i128::from(current.upper()).checked_sub(i128::from(current.lower()))
        else {
            return false;
        };
        if span <= 0
            || span > working_probe::MAX_INT_PROBE_SPAN
            || value < current.lower()
            || value > current.upper()
        {
            return false;
        }
        let col_view = working_row::ColumnView {
            boxes,
            opens,
            kinds,
        };
        let Ok(fixed) = engine_column::Bounds::new(value, value) else {
            return false;
        };
        let matrix = incidence.matrix(rows, boxes.len());
        let (cliques, implications) = clique_cache.table_and_implications(rows, col_view);
        let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
        let branch_impls = (!implications.is_empty()).then_some(implications);
        for branch_val in current.lower()..=current.upper() {
            if branch_val == value {
                continue;
            }
            let outcome = working_probe::ProbeMath::propagate_with_implications(
                &matrix,
                col_view,
                column.get(),
                branch_val,
                working_probe::Limits::Replay,
                branch_cliques,
                branch_impls,
            );
            if !matches!(outcome, working_probe::BranchOutcome::Infeasible { .. }) {
                return false;
            }
        }
        if let Some(slot) = boxes.get_mut(column.slot()) {
            *slot = fixed;
        }
        clique_cache.invalidate();

        true
    }

    // Verify a `Record::ProbedSubstituted` binary equivalence/complement by propagating `target = 0/1`
    // under `Limits::Replay` and rewriting live rows.
    pub(super) fn verify_probed_substituted(
        rows: &mut [ReplayRow],
        (incidence, clique_cache): (&mut IncidenceCache, &mut CliqueCache),
        (boxes, opens, kinds): (
            &[engine_column::Bounds],
            &[open::Open],
            &[column::Integrality],
        ),
        substituted: &mut [bool],
        (column, target, relation): (column::Id, column::Id, record::Relation),
    ) -> bool {
        if column == target
            || substituted.get(column.slot()).copied().unwrap_or(true)
            || substituted.get(target.slot()).copied().unwrap_or(true)
        {
            return false;
        }
        let col_view = working_row::ColumnView {
            boxes,
            opens,
            kinds,
        };
        if !working_probe::ProbeMath::is_binary(col_view, column.slot())
            || !working_probe::ProbeMath::is_binary(col_view, target.slot())
        {
            return false;
        }
        let (b0, b1) = {
            let matrix = incidence.matrix(rows, boxes.len());
            let (cliques, implications) = clique_cache.table_and_implications(rows, col_view);
            let branch_cliques = (!cliques.cliques().is_empty()).then_some(cliques);
            let branch_impls = (!implications.is_empty()).then_some(implications);
            (
                working_probe::ProbeMath::propagate_with_implications(
                    &matrix,
                    col_view,
                    target.get(),
                    0,
                    working_probe::Limits::Replay,
                    branch_cliques,
                    branch_impls,
                ),
                working_probe::ProbeMath::propagate_with_implications(
                    &matrix,
                    col_view,
                    target.get(),
                    1,
                    working_probe::Limits::Replay,
                    branch_cliques,
                    branch_impls,
                ),
            )
        };
        let exp0 = match relation {
            record::Relation::Direct => 0_i64,
            record::Relation::Complemented => 1_i64,
        };
        let exp1 = 1 - exp0;
        let ok0 = working_probe::ProbeMath::branch_implies(
            &b0,
            col_view,
            column.get(),
            record::Side::Lower,
            exp0,
        ) && working_probe::ProbeMath::branch_implies(
            &b0,
            col_view,
            column.get(),
            record::Side::Upper,
            exp0,
        );
        let ok1 = working_probe::ProbeMath::branch_implies(
            &b1,
            col_view,
            column.get(),
            record::Side::Lower,
            exp1,
        ) && working_probe::ProbeMath::branch_implies(
            &b1,
            col_view,
            column.get(),
            record::Side::Upper,
            exp1,
        );
        if !ok0 || !ok1 {
            return false;
        }
        let (rhs, coeff) = match relation {
            record::Relation::Direct => (0_i128, 1_i64),
            record::Relation::Complemented => (1_i128, -1_i64),
        };
        let formula = substitute::Formula {
            column,
            rhs,
            terms: vec![(target.get(), coeff)],
        };
        let mut updates: Vec<(usize, substitute::RewrittenRow)> = Vec::new();
        for (slot, other) in rows.iter().enumerate() {
            if other.liveness != liveness::Liveness::Live {
                continue;
            }
            if !other.terms.iter().any(|&(col, _)| col == column.get()) {
                continue;
            }
            let Some(rewritten) = substitute::SubMath::substitute_into_row(
                &other.terms,
                other.lower,
                other.upper,
                boxes,
                opens,
                &formula,
                substitute::Limits::Replay,
            ) else {
                return false;
            };
            updates.push((slot, rewritten));
        }
        for (slot, rewritten) in updates {
            if let Some(other) = rows.get_mut(slot) {
                other.terms = rewritten.terms;
                other.lower = rewritten.lower;
                other.upper = rewritten.upper;
            }
        }
        if let Some(flag) = substituted.get_mut(column.slot()) {
            *flag = true;
        }
        incidence.invalidate();
        clique_cache.invalidate();

        true
    }

    pub(super) struct ReplayMatrix<'a> {
        rows: &'a [ReplayRow],
        by_column: &'a [Vec<u32>],
    }

    impl working_probe::ProbeMatrix for ReplayMatrix<'_> {
        fn row(&self, slot: u32) -> Option<working_probe::RowRef<'_>> {
            let listed = self
                .rows
                .get(usize::try_from(slot).ok()?)
                .filter(|listed| {
                    listed.liveness == liveness::Liveness::Live
                        && listed.guard != guard::Guard::Aside
                })?;

            Some(working_probe::RowRef {
                terms: &listed.terms,
                lower: listed.lower,
                upper: listed.upper,
            })
        }

        fn for_each_incident_row(
            &self,
            col_slot: u32,
            mut visit: impl FnMut(u32) -> ControlFlow<()>,
        ) {
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entries) = self.by_column.get(idx)
            {
                for &row_slot in entries {
                    if visit(row_slot).is_break() {
                        break;
                    }
                }
            }
        }
    }
}

use milp_simplex::column as engine_column;

use crate::model::{column, problem, row};
use crate::presolve::protected::guard;
use crate::presolve::working::probe as working_probe;
use crate::presolve::working::row::{self as working_row, liveness, open, span};
use crate::presolve::working::{canonical, strengthen, substitute};
use crate::presolve::{clique, implied, outcome, record, working};

/// Independent verifier for presolve infeasibility proofs.
///
/// Replays reduction records directly from the original problem's rows, bounds, and integrality
/// without relying on presolve's internal working state, and extracts minimal dependency chains
/// sufficient to justify a terminal [`outcome::Contradiction`].
pub struct Replay;

impl Replay {
    /// Returns `true` when every record in `records` is validly implied from `problem` in order
    /// and `contradiction` holds over the resulting state.
    pub fn check(
        problem: &problem::MipProblem,
        records: &[record::Record],
        contradiction: outcome::Contradiction,
    ) -> bool {
        let mut boxes: Vec<engine_column::Bounds> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.bounds())
            .collect();
        let mut opens: Vec<open::Open> = problem
            .columns()
            .iter()
            .map(|(_, listed)| open::Open::of(listed))
            .collect();
        let mut kinds: Vec<column::Integrality> = problem
            .columns()
            .iter()
            .map(|(_, listed)| listed.integrality())
            .collect();
        let mut aside = vec![false; problem.rows().len()];
        for indicator in problem.indicators().records() {
            if let Some(flag) = aside.get_mut(indicator.row().slot()) {
                *flag = true;
            }
        }
        let mut rows: Vec<probe::ReplayRow> = problem
            .rows()
            .iter()
            .enumerate()
            .map(|(slot, (_, listed))| {
                let (lower, upper) = working::Working::sides(listed.range());
                let row_guard = if matches!(listed.origin(), row::Origin::Model(_))
                    && aside.get(slot).copied().unwrap_or(false)
                {
                    guard::Guard::Aside
                } else {
                    guard::Guard::Open
                };
                probe::ReplayRow {
                    terms: listed
                        .terms()
                        .iter()
                        .map(|(column, a)| (column.get(), *a))
                        .collect(),
                    lower,
                    upper,
                    liveness: liveness::Liveness::Live,
                    guard: row_guard,
                }
            })
            .collect();
        let mut substituted = vec![false; boxes.len()];
        let mut incidence = probe::IncidenceCache::new();
        let mut clique_cache = probe::CliqueCache::new();
        for listed in records {
            if !Replay::step(
                &mut rows,
                (&mut incidence, &mut clique_cache),
                (&mut boxes, &mut opens),
                (&mut kinds, &mut substituted),
                *listed,
            ) {
                return false;
            }
        }

        match contradiction {
            outcome::Contradiction::Row(row) => Replay::span(&rows, (&boxes, &opens), row)
                .is_some_and(|(span, lower, upper)| span.misses(lower, upper)),
            outcome::Contradiction::CliqueRow { row, witness } => Replay::clique_row_misses(
                &rows,
                &mut clique_cache,
                (&boxes, &opens),
                &kinds,
                row,
                witness,
            ),
            outcome::Contradiction::Column { column, row } => Replay::implied(
                &rows,
                (&boxes, &opens),
                &kinds,
                column,
                row,
            )
            .is_some_and(|derived| {
                derived.into_iter().flatten().any(|(side, value)| {
                    let (Some(listed), free) = (
                        boxes.get(column.slot()),
                        open::Open::at(&opens, column.slot()),
                    ) else {
                        return false;
                    };
                    match side {
                        record::Side::Upper => !free.lower && value < i128::from(listed.lower()),
                        record::Side::Lower => !free.upper && value > i128::from(listed.upper()),
                    }
                })
            }),
            outcome::Contradiction::CliqueColumn {
                column,
                row,
                witness,
            } => Replay::clique_implied(
                &rows,
                &mut clique_cache,
                (&boxes, &opens),
                &kinds,
                column,
                row,
                witness,
            )
            .is_some_and(|derived| {
                derived.into_iter().flatten().any(|(side, value)| {
                    let (Some(listed), free) = (
                        boxes.get(column.slot()),
                        open::Open::at(&opens, column.slot()),
                    ) else {
                        return false;
                    };
                    match side {
                        record::Side::Upper => !free.lower && value < i128::from(listed.lower()),
                        record::Side::Lower => !free.upper && value > i128::from(listed.upper()),
                    }
                })
            }),
            outcome::Contradiction::RowDivisor { row, divisor } => rows
                .get(row.slot())
                .filter(|listed| listed.liveness == liveness::Liveness::Live)
                .is_some_and(|listed| {
                    matches!(
                        strengthen::RowMath::apply_scale(
                            &listed.terms,
                            listed.lower,
                            listed.upper,
                            &boxes,
                            &opens,
                            &kinds,
                            divisor,
                        ),
                        strengthen::ScaleResult::Infeasible
                    )
                }),
            outcome::Contradiction::ParallelRows { first, second } => {
                if first == second {
                    return false;
                }
                let (Some(a), Some(b)) = (
                    rows.get(first.slot())
                        .filter(|listed| listed.liveness == liveness::Liveness::Live),
                    rows.get(second.slot())
                        .filter(|listed| listed.liveness == liveness::Liveness::Live),
                ) else {
                    return false;
                };

                canonical::Canonical::parallel_conflict(
                    (&a.terms, a.lower, a.upper),
                    (&b.terms, b.lower, b.upper),
                    &boxes,
                    &opens,
                    &kinds,
                )
            }
        }
    }

    /// Extracts the minimal ordered subsequence of `records` that `contradiction` depends on.
    pub fn chain(
        problem: &problem::MipProblem,
        records: &[record::Record],
        contradiction: outcome::Contradiction,
    ) -> Vec<record::Record> {
        chain::Chain::extract(problem, records, contradiction)
    }

    // One record checked against the boxes and rows, then applied to them.
    fn step(
        rows: &mut [probe::ReplayRow],
        (incidence, clique_cache): (&mut probe::IncidenceCache, &mut probe::CliqueCache),
        (boxes, opens): (&mut [engine_column::Bounds], &mut [open::Open]),
        (kinds, substituted): (&mut [column::Integrality], &mut [bool]),
        listed: record::Record,
    ) -> bool {
        match listed {
            record::Record::Tightened {
                column,
                side,
                value,
                row,
            } => {
                let implied = Replay::implied(rows, (boxes, opens), kinds, column, row)
                    .is_some_and(|derived| {
                        derived.into_iter().flatten().any(|(by, bound)| {
                            by == side
                                && match side {
                                    record::Side::Upper => bound <= i128::from(value),
                                    record::Side::Lower => bound >= i128::from(value),
                                }
                        })
                    });
                let Some(current) = boxes.get_mut(column.slot()) else {
                    return false;
                };
                let narrowed = match side {
                    record::Side::Upper => engine_column::Bounds::new(current.lower(), value),
                    record::Side::Lower => engine_column::Bounds::new(value, current.upper()),
                };
                match (implied, narrowed) {
                    (true, Ok(narrowed)) => {
                        *current = narrowed;
                        if let Some(flags) = opens.get_mut(column.slot()) {
                            match side {
                                record::Side::Upper => flags.upper = false,
                                record::Side::Lower => flags.lower = false,
                            }
                        }
                        clique_cache.invalidate();
                        true
                    }
                    (_, _) => false,
                }
            }
            record::Record::CliqueTightened {
                column,
                side,
                value,
                row,
                witness,
            } => {
                if open::Open::at(opens, column.slot()).any()
                    && value.unsigned_abs() > engine_column::Bounds::LIMIT.unsigned_abs()
                {
                    return false;
                }
                let implied = Replay::clique_implied(
                    rows,
                    clique_cache,
                    (boxes, opens),
                    kinds,
                    column,
                    row,
                    witness,
                )
                .is_some_and(|derived| {
                    derived.into_iter().flatten().any(|(by, bound)| {
                        by == side
                            && match side {
                                record::Side::Upper => bound <= i128::from(value),
                                record::Side::Lower => bound >= i128::from(value),
                            }
                    })
                });
                let Some(current) = boxes.get_mut(column.slot()) else {
                    return false;
                };
                let narrowed = match side {
                    record::Side::Upper => engine_column::Bounds::new(current.lower(), value),
                    record::Side::Lower => engine_column::Bounds::new(value, current.upper()),
                };
                match (implied, narrowed) {
                    (true, Ok(narrowed)) => {
                        *current = narrowed;
                        if let Some(flags) = opens.get_mut(column.slot()) {
                            match side {
                                record::Side::Upper => flags.upper = false,
                                record::Side::Lower => flags.lower = false,
                            }
                        }
                        clique_cache.invalidate();
                        true
                    }
                    (_, _) => false,
                }
            }
            record::Record::ProbedTightened {
                column,
                side,
                value,
                probe,
            } => probe::verify_probed_tightened(
                rows,
                (incidence, clique_cache),
                boxes,
                opens,
                kinds,
                probe::ProbedTightening {
                    column,
                    side,
                    value,
                    probe,
                },
            ),
            record::Record::RowRemoved { row } => {
                let within = Replay::span(rows, (boxes, opens), row)
                    .is_some_and(|(span, lower, upper)| span.within(lower, upper));
                if within && let Some(target) = rows.get_mut(row.slot()) {
                    target.liveness = liveness::Liveness::Removed;
                    incidence.invalidate();
                    clique_cache.invalidate();
                }
                within
            }
            record::Record::CliqueSubsumedRemoved { row, by } => {
                if row == by {
                    return false;
                }
                let (Some(target), Some(witness)) = (
                    rows.get(row.slot())
                        .filter(|listed| listed.liveness == liveness::Liveness::Live),
                    rows.get(by.slot()).filter(|listed| {
                        listed.liveness == liveness::Liveness::Live
                            && listed.guard != guard::Guard::Aside
                    }),
                ) else {
                    return false;
                };
                let subsumed = clique::CliqueTable::row_subsumed_by(
                    clique::RowSlice {
                        terms: &target.terms,
                        lower: target.lower,
                        upper: target.upper,
                    },
                    clique::RowSlice {
                        terms: &witness.terms,
                        lower: witness.lower,
                        upper: witness.upper,
                    },
                    working_row::ColumnView {
                        boxes,
                        opens,
                        kinds,
                    },
                );
                if subsumed && let Some(target) = rows.get_mut(row.slot()) {
                    target.liveness = liveness::Liveness::Removed;
                    incidence.invalidate();
                    clique_cache.invalidate();
                }
                subsumed
            }
            record::Record::CliqueRowRemoved { row } => {
                let Some(target) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let col_view = working_row::ColumnView {
                    boxes,
                    opens,
                    kinds,
                };
                let table = clique_cache.table(rows, col_view);
                let bounds =
                    table.row_clique_bounds_excluding(&target.terms, col_view, None, row.get());
                let valid = match bounds {
                    clique::CliqueBounds::Infeasible => true,
                    clique::CliqueBounds::Bounded { least, most, .. } => {
                        target.lower.is_none_or(|lo| least.is_some_and(|l| l >= lo))
                            && target.upper.is_none_or(|hi| most.is_some_and(|u| u <= hi))
                    }
                    clique::CliqueBounds::Unknown => false,
                };
                if valid && let Some(target) = rows.get_mut(row.slot()) {
                    target.liveness = liveness::Liveness::Removed;
                    incidence.invalidate();
                    clique_cache.invalidate();
                }
                valid
            }
            record::Record::CliqueSideDropped { row, side } => {
                let Some(target) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let (Some(lo), Some(hi)) = (target.lower, target.upper) else {
                    return false;
                };
                if lo >= hi {
                    return false;
                }
                let col_view = working_row::ColumnView {
                    boxes,
                    opens,
                    kinds,
                };
                let table = clique_cache.table(rows, col_view);
                let bounds =
                    table.row_clique_bounds_excluding(&target.terms, col_view, None, row.get());
                let valid = match bounds {
                    clique::CliqueBounds::Infeasible => true,
                    clique::CliqueBounds::Bounded { least, most, .. } => match side {
                        record::Side::Lower => least.is_some_and(|l| l >= lo),
                        record::Side::Upper => most.is_some_and(|u| u <= hi),
                    },
                    clique::CliqueBounds::Unknown => false,
                };
                if !valid {
                    return false;
                }
                if let Some(target) = rows.get_mut(row.slot()) {
                    match side {
                        record::Side::Lower => target.lower = None,
                        record::Side::Upper => target.upper = None,
                    }
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::SideDropped { row, side } => {
                let Some(target) = rows
                    .get_mut(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let (Some(lo), Some(hi)) = (target.lower, target.upper) else {
                    return false;
                };
                if lo >= hi {
                    return false;
                }
                let Some(row_span) = span::Span::over(&target.terms, boxes, opens) else {
                    return false;
                };
                let valid = match side {
                    record::Side::Lower => row_span.open().0 == 0 && row_span.least() >= lo,
                    record::Side::Upper => row_span.open().1 == 0 && row_span.most() <= hi,
                };
                if !valid {
                    return false;
                }
                match side {
                    record::Side::Lower => target.lower = None,
                    record::Side::Upper => target.upper = None,
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::RowScaled { row, divisor } => {
                let Some(target) = rows
                    .get_mut(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                match strengthen::RowMath::apply_scale(
                    &target.terms,
                    target.lower,
                    target.upper,
                    boxes,
                    opens,
                    kinds,
                    divisor,
                ) {
                    strengthen::ScaleResult::Scaled {
                        terms,
                        lower,
                        upper,
                    } => {
                        target.terms = terms;
                        target.lower = lower;
                        target.upper = upper;
                        incidence.invalidate();
                        clique_cache.invalidate();
                        true
                    }
                    strengthen::ScaleResult::Infeasible | strengthen::ScaleResult::Invalid => false,
                }
            }
            record::Record::CoefficientTightened { row, column, delta } => {
                let Some(target) = rows
                    .get_mut(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let Some(tightened) = strengthen::RowMath::apply_coefficient_tighten(
                    &target.terms,
                    target.lower,
                    target.upper,
                    working_row::ColumnView {
                        boxes,
                        opens,
                        kinds,
                    },
                    column.get(),
                    delta,
                ) else {
                    return false;
                };
                if let Some(entry) = target.terms.get_mut(tightened.pos) {
                    entry.1 = tightened.coeff;
                }
                target.lower = tightened.lower;
                target.upper = tightened.upper;
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::CliqueCoefficientTightened {
                row,
                column,
                delta,
                witness,
            } => {
                if delta <= 0 {
                    return false;
                }
                let Some(target) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                if !matches!(
                    (target.lower, target.upper),
                    (None, Some(_)) | (Some(_), None)
                ) {
                    return false;
                }
                let col_view = working_row::ColumnView {
                    boxes,
                    opens,
                    kinds,
                };
                let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                    &target.terms,
                    target.lower,
                    target.upper,
                    col_view,
                    column.get(),
                ) else {
                    return false;
                };
                enum CliqueCheck {
                    Bounded(i128),
                    Vacuous,
                    Unknown,
                }
                let check = match witness {
                    Some(w_id) => {
                        if w_id == row {
                            return false;
                        }
                        let Some(w_row) = rows.get(w_id.slot()).filter(|listed| {
                            listed.liveness == liveness::Liveness::Live
                                && listed.guard != guard::Guard::Aside
                        }) else {
                            return false;
                        };
                        let bounds = clique::CliqueTable::single_clique_bounds(
                            &target.terms,
                            col_view,
                            (column.get(), slack_val),
                            clique::RowSlice {
                                terms: &w_row.terms,
                                lower: w_row.lower,
                                upper: w_row.upper,
                            },
                        );
                        match (target.lower, target.upper, bounds) {
                            (None, Some(_), Some((_, Some(hi)))) => CliqueCheck::Bounded(hi),
                            (Some(_), None, Some((Some(lo), _))) => CliqueCheck::Bounded(lo),
                            _ => CliqueCheck::Unknown,
                        }
                    }
                    None => {
                        let table = clique_cache.table(rows, col_view);
                        match table.row_clique_bounds(
                            &target.terms,
                            col_view,
                            Some((column.get(), slack_val)),
                        ) {
                            clique::CliqueBounds::Bounded { least, most, .. } => {
                                match (target.lower, target.upper) {
                                    (None, Some(_)) => {
                                        most.map_or(CliqueCheck::Unknown, CliqueCheck::Bounded)
                                    }
                                    (Some(_), None) => {
                                        least.map_or(CliqueCheck::Unknown, CliqueCheck::Bounded)
                                    }
                                    _ => CliqueCheck::Unknown,
                                }
                            }
                            clique::CliqueBounds::Infeasible => CliqueCheck::Vacuous,
                            clique::CliqueBounds::Unknown => CliqueCheck::Unknown,
                        }
                    }
                };
                let tightened = match check {
                    CliqueCheck::Bounded(m_bound) => {
                        strengthen::RowMath::apply_coefficient_tighten_with_bound(
                            &target.terms,
                            target.lower,
                            target.upper,
                            col_view,
                            column.get(),
                            delta,
                            m_bound,
                        )
                    }
                    CliqueCheck::Vacuous => strengthen::RowMath::apply_vacuous_coefficient_tighten(
                        &target.terms,
                        target.lower,
                        target.upper,
                        col_view,
                        column.get(),
                        delta,
                    ),
                    CliqueCheck::Unknown => None,
                };
                let Some(tightened) = tightened else {
                    return false;
                };
                if let Some(target) = rows.get_mut(row.slot()) {
                    if let Some(entry) = target.terms.get_mut(tightened.pos) {
                        entry.1 = tightened.coeff;
                    }
                    target.lower = tightened.lower;
                    target.upper = tightened.upper;
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::ProbedCoefficientTightened {
                row,
                column,
                delta,
                probe,
            } => {
                if delta <= 0 {
                    return false;
                }
                let Some(target) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let sense = match (target.lower, target.upper) {
                    (None, Some(_)) => record::Side::Upper,
                    (Some(_), None) => record::Side::Lower,
                    _ => return false,
                };
                let col_view = working_row::ColumnView {
                    boxes,
                    opens,
                    kinds,
                };
                let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                    &target.terms,
                    target.lower,
                    target.upper,
                    col_view,
                    column.get(),
                ) else {
                    return false;
                };
                let matrix = incidence.matrix(rows, boxes.len());
                let (probed_bound, _) = working_probe::ProbeMath::probed_row_bound(
                    &matrix,
                    col_view,
                    &target.terms,
                    (column.get(), slack_val),
                    (probe.get(), sense),
                    working_probe::Limits::Replay,
                    None,
                );
                let tightened = match probed_bound {
                    working_probe::ProbedRowBound::Bounded(m_bound) => {
                        strengthen::RowMath::apply_coefficient_tighten_with_bound(
                            &target.terms,
                            target.lower,
                            target.upper,
                            col_view,
                            column.get(),
                            delta,
                            m_bound,
                        )
                    }
                    working_probe::ProbedRowBound::Vacuous => {
                        strengthen::RowMath::apply_vacuous_coefficient_tighten(
                            &target.terms,
                            target.lower,
                            target.upper,
                            col_view,
                            column.get(),
                            delta,
                        )
                    }
                    working_probe::ProbedRowBound::Unknown => None,
                };
                let Some(tightened) = tightened else {
                    return false;
                };
                if let Some(target) = rows.get_mut(row.slot()) {
                    if let Some(entry) = target.terms.get_mut(tightened.pos) {
                        entry.1 = tightened.coeff;
                    }
                    target.lower = tightened.lower;
                    target.upper = tightened.upper;
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::RowMerged { row, into } => {
                if row == into {
                    return false;
                }
                let (Some(target), Some(other)) = (
                    rows.get(into.slot())
                        .filter(|listed| listed.liveness == liveness::Liveness::Live),
                    rows.get(row.slot())
                        .filter(|listed| listed.liveness == liveness::Liveness::Live),
                ) else {
                    return false;
                };
                let merged = canonical::Canonical::merge_rows(
                    (&target.terms, target.lower, target.upper),
                    (&other.terms, other.lower, other.upper),
                    boxes,
                    opens,
                    kinds,
                );
                let canonical::MergeResult::Merged {
                    terms,
                    lower,
                    upper,
                } = merged
                else {
                    return false;
                };
                if let Some(target) = rows.get_mut(into.slot()) {
                    target.terms = terms;
                    target.lower = lower;
                    target.upper = upper;
                }
                if let Some(other) = rows.get_mut(row.slot()) {
                    other.liveness = liveness::Liveness::Removed;
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::ImpliedInteger { column, row } => {
                if kinds.get(column.slot()) != Some(&column::Integrality::Continuous) {
                    return false;
                }
                let Some(listed) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                if !substitute::SubMath::verify_implied_integer(
                    &listed.terms,
                    listed.lower,
                    listed.upper,
                    boxes,
                    opens,
                    kinds,
                    column.get(),
                ) {
                    return false;
                }
                if let Some(kind) = kinds.get_mut(column.slot()) {
                    *kind = column::Integrality::Integer;
                }
                clique_cache.invalidate();
                true
            }
            record::Record::Substituted { column, row } => {
                let Some(defining) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                let Some(formula) = substitute::SubMath::extract_divisible_formula(
                    &defining.terms,
                    defining.lower,
                    defining.upper,
                    working_row::ColumnView {
                        boxes,
                        opens,
                        kinds,
                    },
                    column.get(),
                    substitute::Limits::Replay,
                ) else {
                    return false;
                };
                let mut updates: Vec<(usize, substitute::RewrittenRow)> = Vec::new();
                for (slot, other) in rows.iter().enumerate() {
                    if slot == row.slot() || other.liveness != liveness::Liveness::Live {
                        continue;
                    }
                    if !other.terms.iter().any(|&(col, _)| col == column.get()) {
                        continue;
                    }
                    let Some(rewritten) = substitute::SubMath::substitute_into_row(
                        &other.terms,
                        other.lower,
                        other.upper,
                        boxes,
                        opens,
                        &formula,
                        substitute::Limits::Replay,
                    ) else {
                        return false;
                    };
                    updates.push((slot, rewritten));
                }
                for (slot, rewritten) in updates {
                    if let Some(other) = rows.get_mut(slot) {
                        other.terms = rewritten.terms;
                        other.lower = rewritten.lower;
                        other.upper = rewritten.upper;
                    }
                }
                if let Some(defining) = rows.get_mut(row.slot()) {
                    defining.liveness = liveness::Liveness::Removed;
                }
                if let Some(flag) = substituted.get_mut(column.slot()) {
                    *flag = true;
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::BoundSubstituted { column, row } => {
                if substituted.get(column.slot()).copied().unwrap_or(false) {
                    return false;
                }
                let Some(defining) = rows
                    .get(row.slot())
                    .filter(|listed| listed.liveness == liveness::Liveness::Live)
                else {
                    return false;
                };
                for (slot, other) in rows.iter().enumerate() {
                    if slot == row.slot() || other.liveness != liveness::Liveness::Live {
                        continue;
                    }
                    if other
                        .terms
                        .iter()
                        .any(|&(col, a)| col == column.get() && a != 0)
                    {
                        return false;
                    }
                }
                let Some(formula) = substitute::SubMath::extract_bound_substitution(
                    &defining.terms,
                    defining.lower,
                    defining.upper,
                    working_row::ColumnView {
                        boxes,
                        opens,
                        kinds,
                    },
                    column.get(),
                    substitute::Limits::Replay,
                ) else {
                    return false;
                };
                if let Some(target) = rows.get_mut(row.slot()) {
                    target.terms = formula.new_row_terms;
                    target.lower = formula.new_lower;
                    target.upper = formula.new_upper;
                }
                if let Some(flag) = substituted.get_mut(column.slot()) {
                    *flag = true;
                }
                incidence.invalidate();
                clique_cache.invalidate();
                true
            }
            record::Record::ProbedSubstituted {
                column,
                target,
                relation,
            } => probe::verify_probed_substituted(
                rows,
                (incidence, clique_cache),
                (boxes, opens, kinds),
                substituted,
                (column, target, relation),
            ),
            record::Record::Fixed {
                column,
                value,
                fixing: record::Fixing::Chosen,
            } => match (
                boxes.get_mut(column.slot()),
                engine_column::Bounds::new(value, value),
            ) {
                (Some(current), Ok(fixed))
                    if !open::Open::at(opens, column.slot()).any()
                        && current.lower() <= value
                        && value <= current.upper() =>
                {
                    *current = fixed;
                    clique_cache.invalidate();
                    true
                }
                (_, _) => false,
            },
            record::Record::Fixed {
                column,
                value,
                fixing: record::Fixing::Probed,
            } => probe::verify_probed_fix(
                rows,
                (incidence, clique_cache),
                boxes,
                opens,
                kinds,
                column,
                value,
            ),
            record::Record::Fixed {
                column,
                value,
                fixing: record::Fixing::Forced,
            } => {
                !open::Open::at(opens, column.slot()).any()
                    && boxes
                        .get(column.slot())
                        .is_some_and(|current| current.lower() == value && current.upper() == value)
            }
            // Neither follows from the rows and boxes, so no proof may rest on one: the column
            // passes run after the last point a contradiction can be found.
            record::Record::Fixed {
                fixing: record::Fixing::Dominated | record::Fixing::Dual,
                ..
            }
            | record::Record::Merged { .. }
            | record::Record::Joined { .. } => false,
        }
    }

    fn span(
        rows: &[probe::ReplayRow],
        (boxes, opens): (&[engine_column::Bounds], &[open::Open]),
        row: row::Id,
    ) -> Option<(span::Span, Option<i128>, Option<i128>)> {
        let listed = rows
            .get(row.slot())
            .filter(|listed| listed.liveness == liveness::Liveness::Live)?;

        Some((
            span::Span::over(&listed.terms, boxes, opens)?,
            listed.lower,
            listed.upper,
        ))
    }

    fn implied(
        rows: &[probe::ReplayRow],
        (boxes, opens): (&[engine_column::Bounds], &[open::Open]),
        kinds: &[column::Integrality],
        column: column::Id,
        row: row::Id,
    ) -> Option<[Option<(record::Side, i128)>; 2]> {
        let (span, lower, upper) = Replay::span(rows, (boxes, opens), row)?;
        let listed = rows
            .get(row.slot())
            .filter(|listed| listed.liveness == liveness::Liveness::Live)?;
        let (_, a) = listed
            .terms
            .iter()
            .find(|(slot, _)| *slot == column.get())?;

        Some(implied::Implied::of(
            &span,
            (lower, upper),
            *a,
            (
                *boxes.get(column.slot())?,
                open::Open::at(opens, column.slot()),
            ),
            *kinds.get(column.slot())?,
        ))
    }

    fn has_duplicate_slots(terms: &[(u32, i64)]) -> bool {
        let mut seen: Vec<u32> = terms.iter().map(|&(col, _)| col).collect();
        seen.sort_unstable();
        seen.windows(2)
            .any(|pair| matches!(pair, [left, right] if left == right))
    }

    fn clique_row_misses(
        rows: &[probe::ReplayRow],
        clique_cache: &mut probe::CliqueCache,
        (boxes, opens): (&[engine_column::Bounds], &[open::Open]),
        kinds: &[column::Integrality],
        row: row::Id,
        witness: Option<row::Id>,
    ) -> bool {
        let Some(target) = rows
            .get(row.slot())
            .filter(|listed| listed.liveness == liveness::Liveness::Live)
        else {
            return false;
        };
        if Replay::has_duplicate_slots(&target.terms) {
            return false;
        }
        let col_view = working_row::ColumnView {
            boxes,
            opens,
            kinds,
        };
        match witness {
            Some(w_id) => {
                if w_id == row {
                    return false;
                }
                let Some(w_row) = rows.get(w_id.slot()).filter(|listed| {
                    listed.liveness == liveness::Liveness::Live
                        && listed.guard != guard::Guard::Aside
                }) else {
                    return false;
                };
                let Some((least, most)) = clique::CliqueTable::single_clique_bounds_excluding(
                    &target.terms,
                    col_view,
                    None,
                    clique::RowSlice {
                        terms: &w_row.terms,
                        lower: w_row.lower,
                        upper: w_row.upper,
                    },
                ) else {
                    return false;
                };
                target.upper.is_some_and(|u| least.is_some_and(|l| l > u))
                    || target.lower.is_some_and(|l| most.is_some_and(|u| u < l))
            }
            None => {
                let table = clique_cache.table(rows, col_view);
                match table.row_clique_bounds_excluding(&target.terms, col_view, None, row.get()) {
                    clique::CliqueBounds::Infeasible => true,
                    clique::CliqueBounds::Bounded { least, most, .. } => {
                        target.upper.is_some_and(|u| least.is_some_and(|l| l > u))
                            || target.lower.is_some_and(|l| most.is_some_and(|u| u < l))
                    }
                    clique::CliqueBounds::Unknown => false,
                }
            }
        }
    }

    fn clique_implied(
        rows: &[probe::ReplayRow],
        clique_cache: &mut probe::CliqueCache,
        (boxes, opens): (&[engine_column::Bounds], &[open::Open]),
        kinds: &[column::Integrality],
        column: column::Id,
        row: row::Id,
        witness: Option<row::Id>,
    ) -> Option<[Option<(record::Side, i128)>; 2]> {
        let target = rows
            .get(row.slot())
            .filter(|listed| listed.liveness == liveness::Liveness::Live)?;
        if Replay::has_duplicate_slots(&target.terms) {
            return None;
        }
        let &(_, a) = target
            .terms
            .iter()
            .find(|&&(slot, coeff)| slot == column.get() && coeff != 0)?;
        let col_view = working_row::ColumnView {
            boxes,
            opens,
            kinds,
        };
        let (rest_least, rest_most) = match witness {
            Some(w_id) => {
                if w_id == row {
                    return None;
                }
                let w_row = rows.get(w_id.slot()).filter(|listed| {
                    listed.liveness == liveness::Liveness::Live
                        && listed.guard != guard::Guard::Aside
                })?;
                clique::CliqueTable::single_clique_bounds_excluding(
                    &target.terms,
                    col_view,
                    Some(column.get()),
                    clique::RowSlice {
                        terms: &w_row.terms,
                        lower: w_row.lower,
                        upper: w_row.upper,
                    },
                )?
            }
            None => {
                let table = clique_cache.table(rows, col_view);
                match table.row_clique_bounds_for_column(
                    &target.terms,
                    col_view,
                    column.get(),
                    row.get(),
                ) {
                    clique::CliqueBounds::Bounded { least, most, .. } => (least, most),
                    clique::CliqueBounds::Infeasible | clique::CliqueBounds::Unknown => {
                        return None;
                    }
                }
            }
        };

        Some(implied::Implied::from_rest(
            (rest_least, rest_most),
            (target.lower, target.upper),
            a,
            *kinds.get(column.slot())?,
        ))
    }
}
