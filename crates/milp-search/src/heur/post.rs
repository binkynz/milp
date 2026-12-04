//! Dominance-safe post-schedule large neighborhood search over an open lexicographic suffix.

mod board {
    //! Keep a mutable exact-i128 Place synchronized with an i64 slice, exact level sums and O(1) active-member counts per group, because tentative LNS moves must query active groups and roll back cleanly without heap churn.

    pub(crate) mod scratch {
        //! Pool reusable objective-evaluation buffers, repair worklists, lazy-family queues, and epoch stamp tables across post-schedule LNS candidate trials so tentative moves incur zero per-trial heap allocations.

        use std::collections::BTreeSet;

        // Reusable scratch buffers shared across candidate evaluations in one `Post::run`, grouped by
        // role into evaluation buffers, coupled/auxiliary repair queues, lazy-family queues, and
        // column/row epoch stamp tables.
        #[derive(Debug)]
        pub(crate) struct Scratch {
            pub(crate) eval: EvalBuffers,
            pub(crate) repair: RepairQueues,
            pub(crate) families: FamilyQueues,
            stamps: Stamps,
        }

        // Working objective-evaluation, owned-output, and column-delta buffers.
        #[derive(Debug)]
        pub(crate) struct EvalBuffers {
            pub(crate) owned_buf: Vec<i64>,
            pub(crate) cur_open: Vec<i128>,
            pub(crate) new_holds: Vec<i128>,
            pub(crate) new_open: Vec<i128>,
            pub(crate) combined: Vec<(usize, i128)>,
            pub(crate) deltas: Vec<(usize, i128)>,
        }

        // Reusable queues for coupled unary/opener repair and auxiliary row repair passes.
        #[derive(Debug, Default)]
        pub(crate) struct RepairQueues {
            pub(crate) moved_cols: Vec<usize>,
            pub(crate) unary_ids: Vec<usize>,
            pub(crate) opener_ids: Vec<usize>,
            pub(crate) due: BTreeSet<usize>,
        }

        // Reusable queues for fixed-point lazy-family evaluation and refusal/shared checks.
        #[derive(Debug, Default)]
        pub(crate) struct FamilyQueues {
            pub(crate) dirty_owning: Vec<usize>,
            pub(crate) dirty_check: Vec<usize>,
            pub(crate) batch: Vec<usize>,
            pub(crate) modified_shared: Vec<usize>,
        }

        impl Scratch {
            pub(crate) fn new(
                width: usize,
                height: usize,
                max_owned_len: usize,
                hold_len: usize,
                open_len: usize,
            ) -> Scratch {
                Scratch {
                    eval: EvalBuffers {
                        owned_buf: vec![0_i64; max_owned_len],
                        cur_open: Vec::with_capacity(open_len),
                        new_holds: Vec::with_capacity(hold_len),
                        new_open: Vec::with_capacity(open_len),
                        combined: Vec::new(),
                        deltas: Vec::new(),
                    },
                    repair: RepairQueues::default(),
                    families: FamilyQueues::default(),
                    stamps: Stamps {
                        cols: ColStamps::new(width),
                        rows: RowStamps::new(height),
                    },
                }
            }

            pub(crate) fn copy_open(&mut self, open: &[i128]) {
                self.eval.cur_open.clear();
                self.eval.cur_open.extend_from_slice(open);
            }

            // Advances the column generation counter, clearing stamps on wrap-around.
            pub(crate) fn next_col_gen(&mut self) -> u32 {
                self.stamps.cols.next_gen()
            }

            // Records `before` as the column's original value for `epoch` if not yet seen in this epoch,
            // returning true on first visit.
            pub(crate) fn record_col_orig(&mut self, epoch: u32, col: usize, before: i128) -> bool {
                self.stamps.cols.record(epoch, col, before)
            }

            pub(crate) fn col_orig(&self, col: usize) -> i128 {
                self.stamps.cols.orig(col)
            }

            // Advances the row generation counter, clearing stamps on wrap-around.
            pub(crate) fn next_row_gen(&mut self) -> u32 {
                self.stamps.rows.next_gen()
            }

            // Marks `row` as visited in `epoch`, returning true on first visit.
            pub(crate) fn visit_row(&mut self, epoch: u32, row: usize) -> bool {
                self.stamps.rows.visit(epoch, row)
            }
        }

        #[derive(Debug)]
        struct Stamps {
            cols: ColStamps,
            rows: RowStamps,
        }

        #[derive(Clone, Copy, Debug, Default)]
        struct ColOrigin {
            stamp: u32,
            orig: i128,
        }

        #[derive(Debug)]
        struct ColStamps {
            entries: Vec<ColOrigin>,
            generation: u32,
        }

        impl ColStamps {
            fn new(width: usize) -> ColStamps {
                ColStamps {
                    entries: vec![ColOrigin::default(); width],
                    generation: 0,
                }
            }

            fn next_gen(&mut self) -> u32 {
                match self.generation.checked_add(1) {
                    Some(next) => {
                        self.generation = next;
                        next
                    }
                    None => {
                        self.entries.fill(ColOrigin::default());
                        self.generation = 1;
                        1
                    }
                }
            }

            fn record(&mut self, epoch: u32, col: usize, before: i128) -> bool {
                let Some(entry) = self.entries.get_mut(col) else {
                    return false;
                };
                if entry.stamp == epoch {
                    return false;
                }
                entry.stamp = epoch;
                entry.orig = before;

                true
            }

            fn orig(&self, col: usize) -> i128 {
                self.entries.get(col).map_or(0, |entry| entry.orig)
            }
        }

        #[derive(Debug)]
        struct RowStamps {
            stamps: Vec<u32>,
            generation: u32,
        }

        impl RowStamps {
            fn new(height: usize) -> RowStamps {
                RowStamps {
                    stamps: vec![0_u32; height],
                    generation: 0,
                }
            }

            fn next_gen(&mut self) -> u32 {
                match self.generation.checked_add(1) {
                    Some(next) => {
                        self.generation = next;
                        next
                    }
                    None => {
                        self.stamps.fill(0);
                        self.generation = 1;
                        1
                    }
                }
            }

            fn visit(&mut self, epoch: u32, row: usize) -> bool {
                let Some(stamp) = self.stamps.get_mut(row) else {
                    return false;
                };
                if *stamp == epoch {
                    return false;
                }
                *stamp = epoch;

                true
            }
        }
    }

    use std::sync::Arc;

    use milp_core::control::work;
    use milp_core::index as table;
    use milp_core::model::{column, value};
    use milp_core::space::{lazy, point};

    use crate::heur::improvement::place;
    use crate::heur::post::grouping::group::id;
    use crate::heur::post::{account, index};

    // Mutable incumbent state over an `index::Index` with exact rollback and O(1) group counts.
    #[derive(Clone, Debug)]
    pub(crate) struct Board<'i> {
        index: &'i index::Index,
        place: place::Place,
        values: Vec<i64>,
        hold_vals: Vec<i128>,
        open_vals: Vec<i128>,
        group_active: table::Vec<id::Id, u32>,
        charged_touched: u64,
    }

    impl<'i> Board<'i> {
        pub(crate) fn new(
            index: &'i index::Index,
            start: &point::Point,
            limit: work::Units,
            account: &mut account::Account<'_>,
        ) -> Option<Board<'i>> {
            let place = place::Place::new(Arc::clone(index.layout()), start)?;
            let touched = place.touched();
            account.charge(touched);
            let width = place.width();
            let values: Vec<i64> = (0..width)
                .map(|slot| i64::try_from(place.value(slot)).ok())
                .collect::<Option<Vec<i64>>>()?;
            let wide: Vec<i128> = values.iter().copied().map(i128::from).collect();
            let (eval, obj_read) = index.objective().eval_all(&wide);
            account.charge(obj_read);
            let (hold_vals, open_vals) = eval?;
            let holds_ok = hold_vals
                .iter()
                .zip(index.objective().hold_limits())
                .all(|(&val, &lim)| value::Value::from(val) <= lim);
            if !holds_ok {
                return None;
            }
            // Verify every lazy family on start so the invariant holds for untouched families.
            for family in index.problem().families().iter() {
                if !account.check(limit) {
                    return None;
                }
                let mut fam_meter = work::Meter::default();
                let checked = family.check(start, &mut fam_meter);
                account.charge_family(&fam_meter, 1);
                if checked != lazy::Verdict::Holds {
                    return None;
                }
            }
            let mut group_read = 0_u64;
            let group_active: table::Vec<id::Id, u32> = index
                .groups()
                .values()
                .iter()
                .map(|g| {
                    group_read = group_read
                        .saturating_add(u64::try_from(g.members().len()).unwrap_or(u64::MAX));
                    let cnt = g
                        .members()
                        .iter()
                        .filter(|&&col| place.value(col) > 0)
                        .count();
                    u32::try_from(cnt).unwrap_or(u32::MAX)
                })
                .collect();
            account.charge(group_read);

            Some(Board {
                index,
                place,
                values,
                hold_vals,
                open_vals,
                group_active,
                charged_touched: touched,
            })
        }

        pub(crate) fn clone_metered(&self, account: &mut account::Account<'_>) -> Board<'i> {
            let cost = self
                .index
                .layout()
                .width()
                .saturating_add(self.index.layout().height());
            account.charge(u64::try_from(cost).unwrap_or(u64::MAX));

            self.clone()
        }

        pub(crate) fn index(&self) -> &'i index::Index {
            self.index
        }

        pub(crate) fn hold_vals(&self) -> &[i128] {
            &self.hold_vals
        }

        pub(crate) fn open_vals(&self) -> &[i128] {
            &self.open_vals
        }

        pub(crate) fn values_slice(&self) -> &[i64] {
            &self.values
        }

        pub(crate) fn value(&self, column: usize) -> i128 {
            self.place.value(column)
        }

        pub(crate) fn range(&self, column: usize) -> (i128, i128) {
            self.place.range(column)
        }

        pub(crate) fn activity(&self, row: usize) -> i128 {
            self.place.activity(row)
        }

        pub(crate) fn side(&self, row: usize) -> (i128, i128) {
            self.place.side(row)
        }

        pub(crate) fn shortfall(&self, row: usize) -> i128 {
            self.place.shortfall(row)
        }

        pub(crate) fn rows_of(&self, column: usize) -> &[(usize, i64)] {
            self.place.rows_of(column)
        }

        pub(crate) fn terms(&self, row: usize) -> &[(column::Id, i64)] {
            self.place.terms(row)
        }

        pub(crate) fn allowed(&self, column: usize, value: i128) -> bool {
            self.place.allowed(column, value)
        }

        pub(crate) fn point(&self) -> Option<point::Point> {
            self.place.point()
        }

        pub(crate) fn mark(&self) -> usize {
            self.place.mark()
        }

        pub(crate) fn trail_since(&self, mark: usize) -> &[(usize, i128)] {
            self.place.trail_since(mark)
        }

        pub(crate) fn flush_touched(&mut self, account: &mut account::Account<'_>) {
            let now = self.place.touched();
            let delta = now.saturating_sub(self.charged_touched);
            self.charged_touched = now;
            if delta > 0 {
                account.charge(delta);
            }
        }

        pub(crate) fn group_active(&self, gid: id::Id) -> bool {
            let Some(g) = self.index.group(gid) else {
                return false;
            };
            if let Some(op) = g.opener()
                && self.place.value(op) > 0
            {
                return true;
            }

            self.group_active_members(gid) > 0
        }

        pub(crate) fn group_active_members(&self, gid: id::Id) -> usize {
            self.group_active
                .get(gid)
                .copied()
                .and_then(|c| usize::try_from(c).ok())
                .unwrap_or(0)
        }

        // Owned-column contribution of a group to the first open objective (for generic move priority).
        pub(crate) fn group_owned_first_cost(
            &self,
            gid: id::Id,
            account: &mut account::Account<'_>,
        ) -> i128 {
            let Some(g) = self.index.group(gid) else {
                return 0;
            };
            let owned = g.owned_cols();
            account.charge(u64::try_from(owned.len()).unwrap_or(u64::MAX));
            let mut total = 0_i128;
            for &slot in owned {
                let c = self.index.objective().first_open_cost(slot);
                total = total.saturating_add(i128::from(c).saturating_mul(self.place.value(slot)));
            }

            total
        }

        // Whether raising `column` by `take` breaks a hard non-gating, non-unary, non-owned upper side
        // (such as a pairwise exclusion or cardinality cap) that is currently satisfied.
        pub(crate) fn breaks_hard_upper(
            &self,
            column: usize,
            take: i128,
            skip_row: usize,
            account: &mut account::Account<'_>,
        ) -> bool {
            let mut scanned = 0_u64;
            for &(other, a) in self.place.rows_of(column) {
                scanned = scanned.saturating_add(1);
                if other != skip_row
                    && !self.index.row_has_owned(other)
                    && !self.index.is_gating_row(other)
                    && !self.index.is_unary_row(other)
                    && self.place.shortfall(other) == 0
                    && place::Place::short(
                        self.place
                            .activity(other)
                            .saturating_add(i128::from(a).saturating_mul(take)),
                        self.place.side(other),
                    ) < 0
                {
                    account.charge(scanned);
                    return true;
                }
            }
            account.charge(scanned);

            false
        }

        pub(crate) fn set_col(&mut self, column: usize, target: i128) -> bool {
            let Ok(narrow) = i64::try_from(target) else {
                return false;
            };
            let (lo, hi) = self.place.range(column);
            if target < lo || target > hi || !self.place.allowed(column, target) {
                return false;
            }
            let before = self.place.value(column);
            if before == target {
                return true;
            }
            if !self.place.set(column, target) {
                return false;
            }
            if let Some(entry) = self.values.get_mut(column) {
                *entry = narrow;
            }
            self.update_group_counts(column, before, target);

            true
        }

        pub(crate) fn undo_to(&mut self, mark: usize, account: &mut account::Account<'_>) {
            // Walk trail entries in reverse, mirroring Place::undo step-by-step for exact counts.
            let mut idx = self.place.trail_since(mark).len();
            while idx > 0 {
                idx = idx.saturating_sub(1);
                let Some(&(col, before)) = self.place.trail_since(mark).get(idx) else {
                    break;
                };
                let cur = self.values.get(col).copied().map_or(0, i128::from);
                if let (Some(entry), Ok(narrow)) = (self.values.get_mut(col), i64::try_from(before))
                {
                    *entry = narrow;
                }
                self.update_group_counts(col, cur, before);
            }
            self.place.undo(mark);
            self.flush_touched(account);
        }

        pub(crate) fn commit(&mut self, holds: &[i128], open: &[i128]) {
            self.hold_vals.clear();
            self.hold_vals.extend_from_slice(holds);
            self.open_vals.clear();
            self.open_vals.extend_from_slice(open);
            self.place.settle();
        }

        fn update_group_counts(&mut self, column: usize, before: i128, after: i128) {
            let was = before > 0;
            let now = after > 0;
            if was == now {
                return;
            }
            for &gid in self.index.col_groups(column) {
                if self
                    .index
                    .group(gid)
                    .is_some_and(|g| g.opener() != Some(column))
                    && let Some(cnt) = self.group_active.get_mut(gid)
                {
                    *cnt = match now {
                        true => cnt.saturating_add(1),
                        false => cnt.saturating_sub(1),
                    };
                }
            }
        }
    }
}
mod close {
    //! Implement the close-group neighborhood in its own module, because deactivating an active column group and reassigning its covered rows is an independent multi-column move over Board.

    use std::cmp::Reverse;

    use milp_core::control::work;

    use crate::heur::post::grouping::group::id;
    use crate::heur::post::move_set::trial;
    use crate::heur::post::{self, board, mode, move_set, reach, tier};

    // Close-group neighborhood: deactivate one active column group and cover its exposed rows.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct Close;

    impl Close {
        pub(crate) fn pass<'i>(
            &self,
            board: &mut board::Board<'i>,
            kind: mode::Mode,
            limit: work::Units,
            ctx: &mut post::Context<'_, 'i, '_>,
        ) -> bool {
            let index = board.index();
            let groups = index.groups();
            ctx.account
                .charge(u64::try_from(groups.values().len()).unwrap_or(u64::MAX));
            let mut active: Vec<(Reverse<i128>, usize, id::Id)> = groups
                .iter()
                .filter(|&(gid, _)| board.group_active(gid))
                .map(|(gid, _)| {
                    (
                        Reverse(board.group_owned_first_cost(gid, ctx.account)),
                        board.group_active_members(gid),
                        gid,
                    )
                })
                .collect();
            active.sort_unstable();

            for (Reverse(owned_cost), _, gid) in active {
                if !ctx.account.check(limit) {
                    return false;
                }
                let modes: &[reach::Reach] = match (kind, owned_cost > 0) {
                    (mode::Mode::Descent, true) => {
                        &[reach::Reach::ActiveOnly, reach::Reach::AllowInactive]
                    }
                    _ => &[reach::Reach::ActiveOnly],
                };
                for &reach_mode in modes {
                    if !ctx.account.check(limit) {
                        return false;
                    }
                    if self.attempt(board, gid, reach_mode, kind, limit, ctx) {
                        move_set::MoveSet::consider_safe(
                            board,
                            ctx.rank,
                            ctx.best_safe,
                            ctx.account,
                        );
                        return true;
                    }
                }
            }

            false
        }

        fn attempt<'i>(
            &self,
            board: &mut board::Board<'i>,
            gid: id::Id,
            reach_mode: reach::Reach,
            kind: mode::Mode,
            limit: work::Units,
            ctx: &mut post::Context<'_, 'i, '_>,
        ) -> bool {
            let rank = &*ctx.rank;
            let scratch = &mut *ctx.scratch;
            let account = &mut *ctx.account;
            let index = board.index();
            let Some(g) = index.group(gid) else {
                return false;
            };
            scratch.copy_open(board.open_vals());
            let mark = board.mark();

            account.charge(
                u64::try_from(
                    g.members()
                        .len()
                        .saturating_add(usize::from(g.opener().is_some())),
                )
                .unwrap_or(u64::MAX),
            );
            let members: Vec<(usize, i128)> = g
                .members()
                .iter()
                .filter_map(|&col| {
                    let lo = board.range(col).0;
                    let val = board.value(col);
                    (val > lo).then_some((col, lo))
                })
                .collect();
            if members.is_empty()
                && g.opener()
                    .is_none_or(|op| board.value(op) == board.range(op).0)
            {
                return false;
            }

            let mut short_rows = Vec::new();
            for &(col, lo) in &members {
                if !board.set_col(col, lo) {
                    board.undo_to(mark, account);
                    return false;
                }
                for &r in index.col_cover_rows(col) {
                    if board.shortfall(r) > 0 && !short_rows.contains(&r) {
                        short_rows.push(r);
                    }
                }
            }
            if let Some(op) = g.opener() {
                let lo = board.range(op).0;
                if board.value(op) > lo && !board.set_col(op, lo) {
                    board.undo_to(mark, account);
                    return false;
                }
            }

            for r in short_rows {
                if !account.check(limit) {
                    board.undo_to(mark, account);
                    return false;
                }
                let terms = index.cover_row(r);
                account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let mut rem = board.shortfall(r);
                if rem <= 0 {
                    continue;
                }
                let mut cands: Vec<(tier::Tier, i64, usize, i64)> = Vec::new();
                for &(alt, coeff) in terms {
                    if g.contains(alt) {
                        continue;
                    }
                    let (_, hi) = board.range(alt);
                    if board.value(alt) >= hi {
                        continue;
                    }
                    let active_alt = index
                        .col_groups(alt)
                        .iter()
                        .any(|&og| og != gid && board.group_active(og));
                    if !active_alt
                        && reach_mode == reach::Reach::ActiveOnly
                        && !index.col_groups(alt).is_empty()
                    {
                        continue;
                    }
                    let priority = match active_alt {
                        true => tier::Tier::Active,
                        false => tier::Tier::Inactive,
                    };
                    cands.push((priority, index.objective().primary_cost(alt), alt, coeff));
                }
                cands.sort_unstable_by_key(|&(priority, cost, alt, _)| (priority, cost, alt));
                for (_, _, alt, coeff) in cands {
                    if rem <= 0 {
                        break;
                    }
                    let cur = board.value(alt);
                    let (_, hi) = board.range(alt);
                    let room = hi.saturating_sub(cur);
                    if room <= 0 {
                        continue;
                    }
                    let need = rem
                        .unsigned_abs()
                        .div_ceil(u128::from(coeff.unsigned_abs()));
                    let take = i128::try_from(need).unwrap_or(i128::MAX).min(room);
                    if board.breaks_hard_upper(alt, take, r, account) {
                        continue;
                    }
                    if board.set_col(alt, cur.saturating_add(take)) {
                        rem = board.shortfall(r);
                    }
                }
                if board.shortfall(r) > 0 {
                    board.undo_to(mark, account);
                    return false;
                }
            }

            if !trial::Trial.complete_from_mark(board, mark, limit, scratch, account) {
                board.undo_to(mark, account);
                return false;
            }
            if !move_set::MoveSet::is_better(
                kind,
                rank,
                &scratch.eval.new_open,
                &scratch.eval.cur_open,
            ) {
                board.undo_to(mark, account);
                return false;
            }
            board.commit(&scratch.eval.new_holds, &scratch.eval.new_open);

            true
        }
    }

    pub(crate) mod swap {
        use std::cmp::Reverse;
        use std::collections::BTreeMap;

        use milp_core::control::work;

        use crate::heur::post::board::scratch;
        use crate::heur::post::grouping::group::id;
        use crate::heur::post::move_set::trial;
        use crate::heur::post::objective::rank;
        use crate::heur::post::{account, board, move_set};

        // Degree-bounded swap-group neighborhood over `board::Board`.
        #[derive(Clone, Copy, Debug, Default)]
        pub(crate) struct Swap;

        impl Swap {
            const MAX_CANDIDATES: usize = 48;

            pub(crate) fn pass<'i>(
                &self,
                board: &mut board::Board<'i>,
                rank: &mut rank::Rank,
                best_safe: &mut board::Board<'i>,
                limit: work::Units,
                scratch: &mut scratch::Scratch,
                account: &mut account::Account<'_>,
            ) -> bool {
                let index = board.index();
                let groups = index.groups();
                account.charge(u64::try_from(groups.values().len()).unwrap_or(u64::MAX));
                let mut active: Vec<(Reverse<i128>, usize, id::Id)> = groups
                    .iter()
                    .filter(|&(gid, _)| board.group_active(gid))
                    .map(|(gid, _)| {
                        (
                            Reverse(board.group_owned_first_cost(gid, account)),
                            board.group_active_members(gid),
                            gid,
                        )
                    })
                    .collect();
                active.sort_unstable();

                for (_, _, gid) in active {
                    if !account.check(limit) {
                        return false;
                    }
                    let Some(g) = index.group(gid) else {
                        continue;
                    };
                    account.charge(u64::try_from(g.members().len()).unwrap_or(u64::MAX));
                    let active_members: Vec<(usize, i128)> = g
                        .members()
                        .iter()
                        .filter_map(|&col| {
                            let drop_amt = board.value(col).saturating_sub(board.range(col).0);
                            (drop_amt > 0).then_some((col, drop_amt))
                        })
                        .collect();
                    if active_members.is_empty() {
                        continue;
                    }

                    let mut overlap: BTreeMap<id::Id, usize> = BTreeMap::new();
                    for &(col, _) in &active_members {
                        for &r in index.col_cover_rows(col) {
                            if !account.check(limit) {
                                return false;
                            }
                            let terms = index.cover_row(r);
                            account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                            for &(alt, _) in terms {
                                for &other_gid in index.col_groups(alt) {
                                    if other_gid != gid && !board.group_active(other_gid) {
                                        let cnt = overlap.entry(other_gid).or_insert(0);
                                        *cnt = cnt.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                    let mut cands: Vec<(Reverse<usize>, id::Id)> = overlap
                        .into_iter()
                        .map(|(other_gid, cnt)| (Reverse(cnt), other_gid))
                        .collect();
                    cands.sort_unstable();

                    for (_, target_gid) in cands.into_iter().take(Swap::MAX_CANDIDATES) {
                        if !account.check(limit) {
                            return false;
                        }
                        let Some(target_group) = index.group(target_gid) else {
                            continue;
                        };
                        let mut deltas: Vec<(usize, i128)> = Vec::new();
                        for &(col, drop_amt) in &active_members {
                            if !account.check(limit) {
                                return false;
                            }
                            let Some(&r) = index.col_cover_rows(col).first() else {
                                continue;
                            };
                            let terms = index.cover_row(r);
                            account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                            let Some(src_coeff) =
                                terms.iter().find(|&&(c, _)| c == col).map(|&(_, a)| a)
                            else {
                                continue;
                            };
                            let alt_match = terms.iter().find_map(|&(alt, alt_coeff)| {
                                if !target_group.contains(alt) {
                                    return None;
                                }
                                let need = i128::from(src_coeff)
                                    .saturating_mul(drop_amt)
                                    .unsigned_abs()
                                    .div_ceil(u128::from(alt_coeff.unsigned_abs()));
                                let take = i128::try_from(need).unwrap_or(i128::MAX);
                                let room = board.range(alt).1.saturating_sub(board.value(alt));
                                (take <= room).then_some((alt, take))
                            });
                            if let Some((alt, take)) = alt_match {
                                deltas.push((col, -drop_amt));
                                deltas.push((alt, take));
                            }
                        }
                        if deltas.is_empty() {
                            continue;
                        }
                        scratch.copy_open(board.open_vals());
                        let ok = trial::Trial.try_deltas(
                            board,
                            &deltas,
                            limit,
                            scratch,
                            account,
                            |c, b| c < b,
                        );
                        if ok {
                            move_set::MoveSet::consider_safe(board, rank, best_safe, account);
                            return true;
                        }
                    }
                }

                false
            }
        }
    }
}
mod grouping {
    //! Build generic column groups from non-owned opening columns and lazy-family supports once per problem, because unifying both sources lets close-group, swap-group and kick operators work on problems with or without opener binaries.

    use std::collections::BTreeSet;

    use milp_core::index;
    use milp_core::lp::structure::opening;
    use milp_core::model::{column, problem};

    use crate::heur::post::grouping::group::id;
    use crate::heur::post::grouping::role::kind;
    use crate::heur::post::unary;

    // Generic column-group tables built from non-owned opening columns and lazy-family supports.
    #[derive(Clone, Debug)]
    pub(crate) struct Grouping {
        groups: index::Vec<id::Id, group::Group>,
        col_groups: Vec<Vec<id::Id>>,
        col_openers: Vec<Vec<usize>>,
    }

    impl Grouping {
        pub(crate) fn build(
            problem: &problem::MipProblem,
            openers: &opening::Openers,
            roles: &role::Role,
            (unaries, col_unaries): (&[unary::Unary], &[Vec<usize>]),
            col_families: &[Vec<usize>],
        ) -> (Grouping, u64) {
            let width = problem.columns().len();
            let mut read = 0_u64;

            // Map each unary binary back to its driving columns so supports on unary encodings
            // connect to their primary decision columns.
            let mut unary_drivers: Vec<Vec<usize>> = vec![Vec::new(); width];
            for block in unaries {
                read = read.saturating_add(
                    u64::try_from(block.drivers().len().saturating_add(block.binaries().len()))
                        .unwrap_or(u64::MAX),
                );
                let drivers: Vec<usize> = block.drivers().iter().map(|(slot, _)| *slot).collect();
                for &bin in block.binaries() {
                    if let Some(list) = unary_drivers.get_mut(bin) {
                        *list = drivers.clone();
                    }
                }
            }

            let mut groups: index::Vec<id::Id, group::Group> = index::Vec::default();
            let mut col_openers: Vec<Vec<usize>> = vec![Vec::new(); width];
            let mut opener_sets: Vec<BTreeSet<usize>> = Vec::new();

            for opener in openers.openers() {
                let op_slot = opener.column().slot();
                if roles.kind(op_slot) != kind::Kind::Opener {
                    continue;
                }
                read = read.saturating_add(u64::try_from(opener.gated().len()).unwrap_or(u64::MAX));
                let mut members: Vec<usize> = opener
                    .gated()
                    .iter()
                    .map(|(col, _)| col.slot())
                    .filter(|&slot| {
                        slot != op_slot
                            && roles.is_integer_member(slot)
                            && Grouping::is_integer_col(problem, slot)
                    })
                    .collect();
                members.sort_unstable();
                members.dedup();
                if members.is_empty() {
                    continue;
                }
                let mut fams = BTreeSet::new();
                if let Some(list) = col_families.get(op_slot) {
                    fams.extend(list.iter().copied());
                }
                for &m in &members {
                    if let Some(list) = col_openers.get_mut(m) {
                        list.push(op_slot);
                    }
                    if let Some(list) = col_families.get(m) {
                        fams.extend(list.iter().copied());
                    }
                    if let Some(u_list) = col_unaries.get(m) {
                        for &u_idx in u_list {
                            if let Some(block) = unaries.get(u_idx) {
                                for &bin in block.binaries() {
                                    if let Some(fl) = col_families.get(bin) {
                                        fams.extend(fl.iter().copied());
                                    }
                                }
                            }
                        }
                    }
                }
                let mut set: BTreeSet<usize> = members.iter().copied().collect();
                set.insert(op_slot);
                opener_sets.push(set);
                let Some(_) = groups.next() else {
                    break;
                };
                let fam_vec: Vec<usize> = fams.into_iter().collect();
                let owned_cols = Grouping::owned_for(problem, &fam_vec, &mut read);
                groups.push(group::Group::new(Some(op_slot), members, owned_cols));
            }

            // Add support groups from lazy families not wholly covered by an existing opener group.
            for (f_idx, family) in problem.families().iter().enumerate() {
                read =
                    read.saturating_add(u64::try_from(family.support().len()).unwrap_or(u64::MAX));
                let mut members = BTreeSet::new();
                for col in family.support() {
                    let slot = col.slot();
                    match roles.kind(slot) {
                        kind::Kind::Owned | kind::Kind::Opener | kind::Kind::Continuous => continue,
                        kind::Kind::UnaryAux => {
                            if let Some(drivers) = unary_drivers.get(slot) {
                                for &d in drivers {
                                    if roles.is_integer_member(d)
                                        && Grouping::is_integer_col(problem, d)
                                    {
                                        members.insert(d);
                                    }
                                }
                            }
                        }
                        _ => {
                            if Grouping::is_integer_col(problem, slot) {
                                members.insert(slot);
                            }
                        }
                    }
                }
                if members.is_empty() || opener_sets.iter().any(|set| members.is_subset(set)) {
                    continue;
                }
                let Some(_) = groups.next() else {
                    break;
                };
                let member_vec: Vec<usize> = members.iter().copied().collect();
                opener_sets.push(members);
                let owned_cols = Grouping::owned_for(problem, &[f_idx], &mut read);
                groups.push(group::Group::new(None, member_vec, owned_cols));
            }

            let mut col_groups: Vec<Vec<id::Id>> = vec![Vec::new(); width];
            for (gid, g) in groups.iter() {
                read = read.saturating_add(
                    u64::try_from(g.members().len().saturating_add(1)).unwrap_or(u64::MAX),
                );
                if let Some(op) = g.opener()
                    && let Some(list) = col_groups.get_mut(op)
                {
                    list.push(gid);
                }
                for &m in g.members() {
                    if let Some(list) = col_groups.get_mut(m) {
                        list.push(gid);
                    }
                }
            }

            (
                Grouping {
                    groups,
                    col_groups,
                    col_openers,
                },
                read,
            )
        }

        pub(crate) fn table(&self) -> &index::Vec<id::Id, group::Group> {
            &self.groups
        }

        pub(crate) fn get(&self, gid: id::Id) -> Option<&group::Group> {
            self.groups.get(gid)
        }

        pub(crate) fn col_groups(&self, column: usize) -> &[id::Id] {
            self.col_groups.get(column).map_or(&[], Vec::as_slice)
        }

        pub(crate) fn col_openers(&self, column: usize) -> &[usize] {
            self.col_openers.get(column).map_or(&[], Vec::as_slice)
        }

        fn is_integer_col(problem: &problem::MipProblem, slot: usize) -> bool {
            let Ok(raw) = u32::try_from(slot) else {
                return false;
            };

            problem
                .columns()
                .get(milp_core::model::column::Id::new(raw))
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
        }

        fn owned_for(problem: &problem::MipProblem, fams: &[usize], read: &mut u64) -> Vec<usize> {
            let mut seen = BTreeSet::new();
            for &f_idx in fams {
                if let Some(family) = problem.families().iter().nth(f_idx) {
                    *read = read
                        .saturating_add(u64::try_from(family.owned().len()).unwrap_or(u64::MAX));
                    for col in family.owned() {
                        seen.insert(col.slot());
                    }
                }
            }

            seen.into_iter().collect()
        }
    }

    pub(crate) mod group {

        // One generic group of primary columns, optionally gated by a binary opening column, together
        // with the deduplicated owned columns of lazy families touching the group.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Group {
            opener: Option<usize>,
            members: Vec<usize>,
            owned_cols: Vec<usize>,
        }

        impl Group {
            pub(crate) fn new(
                opener: Option<usize>,
                members: Vec<usize>,
                owned_cols: Vec<usize>,
            ) -> Group {
                Group {
                    opener,
                    members,
                    owned_cols,
                }
            }

            pub(crate) fn opener(&self) -> Option<usize> {
                self.opener
            }

            pub(crate) fn members(&self) -> &[usize] {
                &self.members
            }

            pub(crate) fn owned_cols(&self) -> &[usize] {
                &self.owned_cols
            }

            pub(crate) fn contains(&self, column: usize) -> bool {
                self.opener == Some(column) || self.members.binary_search(&column).is_ok()
            }
        }

        pub(crate) mod id {
            use milp_core::index;

            // Dense identifier of a generic column group inside `post::grouping::Grouping`.
            #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
            pub(crate) struct Id(u32);

            impl index::Key for Id {
                fn slot(self) -> usize {
                    self.0 as usize
                }

                fn from_slot(slot: u32) -> Id {
                    Id(slot)
                }
            }
        }
    }

    pub(crate) mod role {

        use milp_core::lp::structure::opening;
        use milp_core::model::column;

        use crate::heur::improvement;
        use crate::heur::post::index::cover;

        // Per-column disjoint classification and list of movable primary integer columns.
        #[derive(Clone, Debug)]
        pub(crate) struct Role {
            kinds: Vec<kind::Kind>,
            primary_cols: Vec<usize>,
        }

        impl Role {
            pub(crate) fn build(
                layout: &improvement::Layout,
                openers: &opening::Openers,
                cover: &cover::Cover,
                col_families: &[Vec<usize>],
                is_owned: &[bool],
                is_unary_aux: &[bool],
            ) -> (Role, u64) {
                let problem = layout.problem();
                let width = problem.columns().len();
                let mut is_opener = vec![false; width];
                let mut read = u64::try_from(openers.openers().len()).unwrap_or(u64::MAX);
                for opener in openers.openers() {
                    let slot = opener.column().slot();
                    if is_owned.get(slot).copied().unwrap_or(false)
                        || is_unary_aux.get(slot).copied().unwrap_or(false)
                    {
                        continue;
                    }
                    if let Some(flag) = is_opener.get_mut(slot) {
                        *flag = true;
                    }
                }

                let mut kinds = Vec::with_capacity(width);
                let mut primary_cols = Vec::new();
                for (col_id, listed) in problem.columns().iter() {
                    let slot = col_id.slot();
                    read = read.saturating_add(1);
                    let integer = listed.integrality() == column::Integrality::Integer;
                    let (lo, hi) = layout.range(slot);
                    let col_kind = if is_owned.get(slot).copied().unwrap_or(false) {
                        kind::Kind::Owned
                    } else if is_unary_aux.get(slot).copied().unwrap_or(false) {
                        kind::Kind::UnaryAux
                    } else if is_opener.get(slot).copied().unwrap_or(false) {
                        kind::Kind::Opener
                    } else if integer
                        && lo == 0
                        && hi == 1
                        && cover.col_cover_rows(slot).is_empty()
                        && col_families.get(slot).is_none_or(Vec::is_empty)
                    {
                        kind::Kind::AuxBinary
                    } else if lo < hi
                        && cover.col_cover_rows(slot).is_empty()
                        && col_families.get(slot).is_none_or(Vec::is_empty)
                        && Role::has_unit_equality(layout, slot, &mut read)
                    {
                        kind::Kind::AuxTotal
                    } else if !integer {
                        kind::Kind::Continuous
                    } else if lo < hi {
                        primary_cols.push(slot);
                        kind::Kind::Primary
                    } else {
                        kind::Kind::Fixed
                    };
                    kinds.push(col_kind);
                }

                (
                    Role {
                        kinds,
                        primary_cols,
                    },
                    read,
                )
            }

            pub(crate) fn kind(&self, column: usize) -> kind::Kind {
                self.kinds.get(column).copied().unwrap_or(kind::Kind::Fixed)
            }

            pub(crate) fn is_integer_member(&self, column: usize) -> bool {
                matches!(
                    self.kind(column),
                    kind::Kind::Primary
                        | kind::Kind::AuxBinary
                        | kind::Kind::AuxTotal
                        | kind::Kind::Fixed
                )
            }

            pub(crate) fn primary_cols(&self) -> &[usize] {
                &self.primary_cols
            }

            fn has_unit_equality(
                layout: &improvement::Layout,
                slot: usize,
                read: &mut u64,
            ) -> bool {
                let rows = layout.rows_of(slot);
                *read = read.saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));

                rows.iter().any(|&(r, a)| {
                    let (rlo, rhi) = layout.side(r);
                    rlo == rhi && (a == 1 || a == -1)
                })
            }
        }

        pub(crate) mod kind {
            // Disjoint role of a column inside post-schedule LNS.
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            pub(crate) enum Kind {
                Owned,
                UnaryAux,
                Opener,
                AuxBinary,
                AuxTotal,
                Primary,
                Fixed,
                Continuous,
            }
        }
    }
}
mod index {
    //! Compose generic objectives, unary encodings, row covers, column roles, column groups and lazy-family adjacency once from MipProblem and Openers, because every LNS move reads this static topology without naming any caller domain.

    use std::sync::Arc;

    use milp_core::index;
    use milp_core::lp::structure::opening;
    use milp_core::model::{level, problem, row};
    use milp_core::space::hold;

    use crate::heur::improvement;
    use crate::heur::post::grouping::group::id;
    use crate::heur::post::grouping::role::kind;
    use crate::heur::post::grouping::{group, role};
    use crate::heur::post::{grouping, objective, shared, unary};

    // Static generic topology extracted once at the start of post-schedule polish.
    #[derive(Clone, Debug)]
    pub(crate) struct Index {
        layout: Arc<improvement::Layout>,
        objective: objective::Objective,
        cover: cover::Cover,
        role: role::Role,
        grouping: grouping::Grouping,
        unaries: Vec<unary::Unary>,
        col_unaries: Vec<Vec<usize>>,
        col_families: Vec<Vec<usize>>,
        owned_families: Vec<Vec<usize>>,
        shared: shared::Shared,
        max_owned_len: usize,
        setup_entries: u64,
    }

    impl Index {
        pub(crate) fn new(
            problem: &problem::MipProblem,
            proven_holds: &[hold::Hold],
            open_rules: &[(level::Id, level::Rule)],
        ) -> Option<Index> {
            let width = problem.columns().len();
            let (objective, obj_read) =
                objective::Objective::new(problem, proven_holds, open_rules)?;

            let row_caps: Vec<(row::Id, i128)> = proven_holds
                .iter()
                .filter_map(|held| {
                    let lvl = problem.objectives().level(held.level())?;
                    let row_id = lvl.row()?;
                    let upper = held.limit().ceil().checked_sub(lvl.offset())?;
                    Some((row_id, upper))
                })
                .collect();
            let layout = Arc::new(improvement::Layout::new(
                Arc::new(problem.clone()),
                &row_caps,
                &[],
            ));

            let mut is_owned = vec![false; width];
            let mut col_families: Vec<Vec<usize>> = vec![Vec::new(); width];
            let mut owned_families: Vec<Vec<usize>> = vec![Vec::new(); width];
            let mut max_owned_len = 0_usize;
            let mut fam_entries = 0_u64;
            for (f_idx, family) in problem.families().iter().enumerate() {
                max_owned_len = max_owned_len.max(family.owned().len());
                fam_entries = fam_entries.saturating_add(
                    u64::try_from(family.support().len().saturating_add(family.owned().len()))
                        .unwrap_or(u64::MAX),
                );
                for col in family.support() {
                    if let Some(list) = col_families.get_mut(col.slot()) {
                        list.push(f_idx);
                    }
                }
                for col in family.owned() {
                    let slot = col.slot();
                    if let Some(flag) = is_owned.get_mut(slot) {
                        *flag = true;
                    }
                    if let Some(list) = owned_families.get_mut(slot) {
                        list.push(f_idx);
                    }
                }
            }
            let shared = match owned_families.iter().any(|list| list.len() > 1) {
                true => shared::Shared::Overlapping,
                false => shared::Shared::Disjoint,
            };

            let (unaries, is_unary_aux, col_unaries, unary_read) =
                unary::Unary::detect(problem, &is_owned);
            let openers = opening::Detection::new(problem).openers(&[]);
            let (cover, cover_read) =
                cover::Cover::build(&layout, &objective, &openers, &is_owned, &is_unary_aux);
            let (role, role_read) = role::Role::build(
                &layout,
                &openers,
                &cover,
                &col_families,
                &is_owned,
                &is_unary_aux,
            );
            let (grouping, group_read) = grouping::Grouping::build(
                problem,
                &openers,
                &role,
                (&unaries, &col_unaries),
                &col_families,
            );

            let setup_entries = obj_read
                .saturating_add(fam_entries)
                .saturating_add(unary_read)
                .saturating_add(openers.read())
                .saturating_add(cover_read)
                .saturating_add(role_read)
                .saturating_add(group_read);

            Some(Index {
                layout,
                objective,
                cover,
                role,
                grouping,
                unaries,
                col_unaries,
                col_families,
                owned_families,
                shared,
                max_owned_len,
                setup_entries,
            })
        }

        pub(crate) fn layout(&self) -> &Arc<improvement::Layout> {
            &self.layout
        }

        pub(crate) fn problem(&self) -> &problem::MipProblem {
            self.layout.problem()
        }

        pub(crate) fn objective(&self) -> &objective::Objective {
            &self.objective
        }

        pub(crate) fn groups(&self) -> &index::Vec<id::Id, group::Group> {
            self.grouping.table()
        }

        pub(crate) fn group(&self, gid: id::Id) -> Option<&group::Group> {
            self.grouping.get(gid)
        }

        pub(crate) fn col_groups(&self, column: usize) -> &[id::Id] {
            self.grouping.col_groups(column)
        }

        pub(crate) fn col_openers(&self, column: usize) -> &[usize] {
            self.grouping.col_openers(column)
        }

        pub(crate) fn col_kind(&self, column: usize) -> kind::Kind {
            self.role.kind(column)
        }

        pub(crate) fn is_gating_row(&self, row: usize) -> bool {
            self.cover.is_gating_row(row)
        }

        pub(crate) fn is_unary_row(&self, row: usize) -> bool {
            self.cover.is_unary_row(row)
        }

        pub(crate) fn row_has_owned(&self, row: usize) -> bool {
            self.cover.row_has_owned(row)
        }

        pub(crate) fn cover_row(&self, row: usize) -> &[(usize, i64)] {
            self.cover.cover_row(row)
        }

        pub(crate) fn cover_row_ids(&self) -> &[usize] {
            self.cover.cover_row_ids()
        }

        pub(crate) fn col_cover_rows(&self, column: usize) -> &[usize] {
            self.cover.col_cover_rows(column)
        }

        pub(crate) fn unaries(&self) -> &[unary::Unary] {
            &self.unaries
        }

        pub(crate) fn col_unaries(&self, column: usize) -> &[usize] {
            self.col_unaries.get(column).map_or(&[], Vec::as_slice)
        }

        pub(crate) fn col_families(&self, column: usize) -> &[usize] {
            self.col_families.get(column).map_or(&[], Vec::as_slice)
        }

        pub(crate) fn owned_families(&self, column: usize) -> &[usize] {
            self.owned_families.get(column).map_or(&[], Vec::as_slice)
        }

        pub(crate) fn shared(&self) -> shared::Shared {
            self.shared
        }

        pub(crate) fn primary_cols(&self) -> &[usize] {
            self.role.primary_cols()
        }

        pub(crate) fn max_owned_len(&self) -> usize {
            self.max_owned_len
        }

        pub(crate) fn setup_entries(&self) -> u64 {
            self.setup_entries
        }
    }

    pub(crate) mod cover {
        use milp_core::lp::structure::opening;
        use milp_core::model::column;

        use crate::heur::improvement;
        use crate::heur::post::objective;

        // Generic row topology and cover-row index built once per post-schedule run.
        #[derive(Clone, Debug)]
        pub(crate) struct Cover {
            is_gating_row: Vec<bool>,
            is_unary_row: Vec<bool>,
            row_has_owned: Vec<bool>,
            cover_rows: Vec<Vec<(usize, i64)>>,
            cover_row_ids: Vec<usize>,
            col_cover_rows: Vec<Vec<usize>>,
        }

        impl Cover {
            const MAX_COVER_TERMS: usize = 1024;

            pub(crate) fn build(
                layout: &improvement::Layout,
                objective: &objective::Objective,
                openers: &opening::Openers,
                is_owned: &[bool],
                is_unary_aux: &[bool],
            ) -> (Cover, u64) {
                let problem = layout.problem();
                let width = problem.columns().len();
                let height = problem.rows().len();
                let is_integer: Vec<bool> = problem
                    .columns()
                    .iter()
                    .map(|(_, listed)| listed.integrality() == column::Integrality::Integer)
                    .collect();
                let mut read = u64::try_from(width).unwrap_or(u64::MAX);

                // Skip lazy-family-owned and unary-aux columns so their VUB rows are never marked gating.
                let mut is_gating_row = vec![false; height];
                for opener in openers.openers() {
                    let op_slot = opener.column().slot();
                    if is_owned.get(op_slot).copied().unwrap_or(false)
                        || is_unary_aux.get(op_slot).copied().unwrap_or(false)
                    {
                        continue;
                    }
                    read =
                        read.saturating_add(u64::try_from(opener.rows().len()).unwrap_or(u64::MAX));
                    for &(r, _) in opener.rows() {
                        if let Some(flag) = is_gating_row.get_mut(r.slot()) {
                            *flag = true;
                        }
                    }
                }

                let mut is_unary_row = vec![false; height];
                let mut row_has_owned = vec![false; height];
                let mut cover_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); height];
                let mut cover_row_ids = Vec::new();
                let mut col_cover_rows: Vec<Vec<usize>> = vec![Vec::new(); width];
                for r in 0..height {
                    let terms = layout.terms(r);
                    read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    let mut has_owned = false;
                    let mut has_unary = false;
                    let mut all_cover_terms = true;
                    for &(col, coeff) in terms {
                        let slot = col.slot();
                        if is_owned.get(slot).copied().unwrap_or(false) {
                            has_owned = true;
                        }
                        if is_unary_aux.get(slot).copied().unwrap_or(false) {
                            has_unary = true;
                            all_cover_terms = false;
                        }
                        if coeff <= 0 || !is_integer.get(slot).copied().unwrap_or(false) {
                            all_cover_terms = false;
                        }
                    }
                    if let Some(entry) = is_unary_row.get_mut(r) {
                        *entry = has_unary;
                    }
                    if let Some(entry) = row_has_owned.get_mut(r) {
                        *entry = has_owned;
                    }
                    let (lower, _) = layout.side(r);
                    let is_cover = !has_owned
                        && !is_gating_row.get(r).copied().unwrap_or(false)
                        && lower > 0
                        && !terms.is_empty()
                        && terms.len() <= Cover::MAX_COVER_TERMS
                        && all_cover_terms;
                    if is_cover {
                        let mut entries: Vec<(usize, i64)> = terms
                            .iter()
                            .map(|(col, coeff)| (col.slot(), *coeff))
                            .collect();
                        entries.sort_by_key(|&(slot, _)| (objective.primary_cost(slot), slot));
                        for &(slot, _) in &entries {
                            if let Some(list) = col_cover_rows.get_mut(slot) {
                                list.push(r);
                            }
                        }
                        if let Some(slot) = cover_rows.get_mut(r) {
                            *slot = entries;
                        }
                        cover_row_ids.push(r);
                    }
                }

                (
                    Cover {
                        is_gating_row,
                        is_unary_row,
                        row_has_owned,
                        cover_rows,
                        cover_row_ids,
                        col_cover_rows,
                    },
                    read,
                )
            }

            pub(crate) fn is_gating_row(&self, row: usize) -> bool {
                self.is_gating_row.get(row).copied().unwrap_or(false)
            }

            pub(crate) fn is_unary_row(&self, row: usize) -> bool {
                self.is_unary_row.get(row).copied().unwrap_or(false)
            }

            pub(crate) fn row_has_owned(&self, row: usize) -> bool {
                self.row_has_owned.get(row).copied().unwrap_or(false)
            }

            pub(crate) fn cover_row(&self, row: usize) -> &[(usize, i64)] {
                self.cover_rows.get(row).map_or(&[], Vec::as_slice)
            }

            pub(crate) fn cover_row_ids(&self) -> &[usize] {
                &self.cover_row_ids
            }

            pub(crate) fn col_cover_rows(&self, column: usize) -> &[usize] {
                self.col_cover_rows.get(column).map_or(&[], Vec::as_slice)
            }
        }
    }
}
mod kick {
    //! Destroy 1-2 active column groups or a small subset of cover rows using a deterministic SplitMix64 sequence and greedily repair feasibility respecting all linear rows, boxes and lazy families, because structured kicks escape local basins while remaining strictly prefix-preserving and always flushing Place touches.

    use std::collections::BTreeSet;

    use milp_core::control::work;
    use milp_core::index as table;

    use crate::heur::draw;
    use crate::heur::post::board::scratch;
    use crate::heur::post::grouping::group::id;
    use crate::heur::post::move_set::trial;
    use crate::heur::post::{self, account, ban, board, move_set, strategy};

    // Deterministic destroy-and-repair kick operator over `board::Board`.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct Kick;

    impl Kick {
        const MAX_REPAIR_CANDIDATES: usize = 16;

        // Clones `base_walk` with metered copy cost, runs destroy and greedy repair, and always
        // flushes every `Place` touch on `trial` into `account` on both success and failure.
        pub(crate) fn run<'i>(
            &self,
            base_walk: &board::Board<'i>,
            iter: u32,
            rng: &mut draw::Draw,
            limit: work::Units,
            ctx: &mut post::Context<'_, 'i, '_>,
        ) -> Option<board::Board<'i>> {
            let mut trial = base_walk.clone_metered(ctx.account);
            let kind = strategy::Strategy::of(iter);
            let chosen = destroy::Destroy::select(&trial, kind, iter, rng, ctx.account)?;
            let ok =
                self.apply_and_repair(&mut trial, &chosen, kind, limit, ctx.scratch, ctx.account);
            trial.flush_touched(ctx.account);
            if !ok {
                return None;
            }
            move_set::MoveSet::consider_safe(&trial, ctx.rank, ctx.best_safe, ctx.account);

            Some(trial)
        }

        fn apply_and_repair(
            &self,
            trial: &mut board::Board<'_>,
            chosen: &destroy::Destroy,
            kind: strategy::Strategy,
            limit: work::Units,
            scratch: &mut scratch::Scratch,
            account: &mut account::Account<'_>,
        ) -> bool {
            let index = trial.index();
            let no_cover = index.cover_row_ids().is_empty();
            let mark = trial.mark();
            let mut short_rows = BTreeSet::new();

            for &col in chosen.cols() {
                let (lo, hi) = trial.range(col);
                let cur = trial.value(col);
                let target = match (cur > lo, no_cover) {
                    (true, _) => lo,
                    (false, true) => cur.saturating_add(1).min(hi),
                    (false, false) => continue,
                };
                if !trial.set_col(col, target) {
                    return false;
                }
                for &r in index.col_cover_rows(col) {
                    if trial.shortfall(r) > 0 {
                        short_rows.insert(r);
                    }
                }
            }
            for &gid in chosen.banned() {
                if let Some(op) = index.group(gid).and_then(|g| g.opener()) {
                    let lo = trial.range(op).0;
                    if trial.value(op) > lo && !trial.set_col(op, lo) {
                        return false;
                    }
                }
            }

            // Count how many broken cover rows each group can help cover (for set-cover steering).
            let mut group_cov: table::Vec<id::Id, usize> = (0..index.groups().values().len())
                .map(|_| 0_usize)
                .collect();
            for &r in &short_rows {
                if !account.check(limit) {
                    return false;
                }
                let terms = index.cover_row(r);
                account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let mut seen_g = BTreeSet::new();
                for &(col, _) in terms {
                    for &gid in index.col_groups(col) {
                        if !chosen.banned().contains(&gid)
                            && seen_g.insert(gid)
                            && let Some(cnt) = group_cov.get_mut(gid)
                        {
                            *cnt = cnt.saturating_add(1);
                        }
                    }
                }
            }

            // Repair broken cover rows, most constrained first (canonical row tie-break).
            let mut repair_rows: Vec<(usize, usize)> = Vec::with_capacity(short_rows.len());
            for r in short_rows {
                if !account.check(limit) {
                    return false;
                }
                let terms = index.cover_row(r);
                account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let opts = terms
                    .iter()
                    .filter(|&&(col, _)| {
                        !index
                            .col_groups(col)
                            .iter()
                            .any(|gid| chosen.banned().contains(gid))
                    })
                    .count();
                repair_rows.push((opts, r));
            }
            repair_rows.sort_unstable();

            for (_, r) in repair_rows {
                if !account.check(limit) {
                    return false;
                }
                while trial.shortfall(r) > 0 {
                    if !account.check(limit) {
                        return false;
                    }
                    let rem = trial.shortfall(r);
                    let terms = index.cover_row(r);
                    account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    let mut best: Option<(usize, i128, (ban::Ban, i128, i128, usize))> = None;
                    let mut checked_inactive = 0_usize;

                    for &(col, coeff) in terms {
                        let cur = trial.value(col);
                        let (_, hi) = trial.range(col);
                        let room = hi.saturating_sub(cur);
                        if room <= 0 {
                            continue;
                        }
                        let is_banned = index
                            .col_groups(col)
                            .iter()
                            .any(|gid| chosen.banned().contains(gid));
                        let is_active = index
                            .col_groups(col)
                            .iter()
                            .any(|&gid| trial.group_active(gid));
                        let cov = index
                            .col_groups(col)
                            .iter()
                            .filter_map(|&gid| group_cov.get(gid).copied())
                            .max()
                            .unwrap_or(0);
                        if is_banned && best.is_some() {
                            continue;
                        }
                        if !is_active
                            && cov < 2
                            && checked_inactive >= Kick::MAX_REPAIR_CANDIDATES
                            && best.is_some()
                        {
                            continue;
                        }
                        if !is_active {
                            checked_inactive = checked_inactive.saturating_add(1);
                        }
                        let need = rem
                            .unsigned_abs()
                            .div_ceil(u128::from(coeff.unsigned_abs()));
                        let take = i128::try_from(need).unwrap_or(i128::MAX).min(room);
                        if trial.breaks_hard_upper(col, take, r, account) {
                            continue;
                        }
                        let target = cur.saturating_add(take);
                        if !trial.allowed(col, target) {
                            continue;
                        }
                        let ban_rank = match is_banned {
                            true => ban::Ban::Banned,
                            false => ban::Ban::Allowed,
                        };
                        let unit_cost =
                            i128::from(index.objective().primary_cost(col)).saturating_mul(take);
                        let cov_bonus = i128::try_from(cov).unwrap_or(0).saturating_mul(500);
                        let open_pen = match is_active {
                            true => 0_i128,
                            false => 1_000_i128,
                        };
                        let score = match kind {
                            strategy::Strategy::CostSmall => {
                                (ban_rank, unit_cost.saturating_sub(cov_bonus), open_pen, col)
                            }
                            strategy::Strategy::CostLarge => (ban_rank, unit_cost, open_pen, col),
                            strategy::Strategy::RandomGroup => (
                                ban_rank,
                                unit_cost.saturating_add(open_pen),
                                cov_bonus.saturating_neg(),
                                col,
                            ),
                            strategy::Strategy::CoverSubset => {
                                (ban::Ban::Allowed, unit_cost, open_pen, col)
                            }
                        };
                        if best.as_ref().is_none_or(|(_, _, bs)| score < *bs) {
                            best = Some((col, target, score));
                        }
                    }

                    let Some((col, target, _)) = best else {
                        return false;
                    };
                    if !trial.set_col(col, target) {
                        return false;
                    }
                }
            }

            if !trial::Trial.complete_from_mark(trial, mark, limit, scratch, account) {
                return false;
            }
            trial.commit(&scratch.eval.new_holds, &scratch.eval.new_open);

            true
        }
    }

    pub(crate) mod destroy {
        use std::cmp::Reverse;
        use std::collections::BTreeSet;

        use crate::heur::draw;
        use crate::heur::post::grouping::group::id;
        use crate::heur::post::{account, board, strategy};

        // Columns selected for destruction together with any banned groups for the current kick.
        #[derive(Clone, Debug)]
        pub(crate) struct Destroy {
            banned: BTreeSet<id::Id>,
            cols: Vec<usize>,
        }

        impl Destroy {
            pub(crate) fn select(
                board: &board::Board<'_>,
                kind: strategy::Strategy,
                iter: u32,
                rng: &mut draw::Draw,
                account: &mut account::Account<'_>,
            ) -> Option<Destroy> {
                let index = board.index();
                let groups = index.groups();
                account.charge(u64::try_from(groups.values().len()).unwrap_or(u64::MAX));
                let active_groups: Vec<id::Id> = groups
                    .iter()
                    .filter(|&(gid, _)| board.group_active(gid))
                    .map(|(gid, _)| gid)
                    .collect();
                let cover_rows = index.cover_row_ids();

                let mut banned: BTreeSet<id::Id> = BTreeSet::new();
                let mut cols: Vec<usize> = Vec::new();

                match kind {
                    strategy::Strategy::CostSmall if !active_groups.is_empty() => {
                        let mut ranked: Vec<(Reverse<i128>, usize, id::Id)> = active_groups
                            .iter()
                            .map(|&gid| {
                                (
                                    Reverse(board.group_owned_first_cost(gid, account)),
                                    board.group_active_members(gid),
                                    gid,
                                )
                            })
                            .collect();
                        ranked.sort_unstable();
                        let offset = usize::try_from(iter / 4).unwrap_or(0) % ranked.len();
                        let count = 2_usize.min(ranked.len());
                        for k in 0..count {
                            if let Some(&(_, _, gid)) =
                                ranked.get((offset.saturating_add(k)) % ranked.len())
                            {
                                banned.insert(gid);
                                Destroy::collect_group(board, gid, &mut cols, account);
                            }
                        }
                    }
                    strategy::Strategy::CostLarge if !active_groups.is_empty() => {
                        let mut ranked: Vec<(Reverse<i128>, Reverse<usize>, id::Id)> =
                            active_groups
                                .iter()
                                .map(|&gid| {
                                    (
                                        Reverse(board.group_owned_first_cost(gid, account)),
                                        Reverse(board.group_active_members(gid)),
                                        gid,
                                    )
                                })
                                .collect();
                        ranked.sort_unstable();
                        let offset = usize::try_from(iter / 4).unwrap_or(0) % ranked.len();
                        let count = 2_usize.min(ranked.len());
                        for k in 0..count {
                            if let Some(&(_, _, gid)) =
                                ranked.get((offset.saturating_add(k)) % ranked.len())
                            {
                                banned.insert(gid);
                                Destroy::collect_group(board, gid, &mut cols, account);
                            }
                        }
                    }
                    strategy::Strategy::RandomGroup if !active_groups.is_empty() => {
                        let count = match active_groups.len() >= 3 {
                            true => 2_usize,
                            false => 1_usize,
                        };
                        for _ in 0..count {
                            let pick = usize::try_from(
                                rng.below(u64::try_from(active_groups.len()).unwrap_or(1))
                                    .unwrap_or(0),
                            )
                            .unwrap_or(0);
                            if let Some(&gid) = active_groups.get(pick)
                                && banned.insert(gid)
                            {
                                Destroy::collect_group(board, gid, &mut cols, account);
                            }
                        }
                    }
                    strategy::Strategy::CostSmall
                    | strategy::Strategy::CostLarge
                    | strategy::Strategy::RandomGroup
                    | strategy::Strategy::CoverSubset => {
                        if !cover_rows.is_empty() {
                            let k = (cover_rows.len() / 5).clamp(2, 8).min(cover_rows.len());
                            let mut picked = BTreeSet::new();
                            for _ in 0..k {
                                let pick = usize::try_from(
                                    rng.below(u64::try_from(cover_rows.len()).unwrap_or(1))
                                        .unwrap_or(0),
                                )
                                .unwrap_or(0);
                                if let Some(&r) = cover_rows.get(pick) {
                                    picked.insert(r);
                                }
                            }
                            for r in picked {
                                let terms = index.cover_row(r);
                                account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                                for &(col, _) in terms {
                                    if board.value(col) > board.range(col).0 {
                                        cols.push(col);
                                    }
                                }
                            }
                        } else {
                            let prim = index.primary_cols();
                            if prim.is_empty() {
                                return None;
                            }
                            let count = 2_usize.min(prim.len());
                            for _ in 0..count {
                                let pick = usize::try_from(
                                    rng.below(u64::try_from(prim.len()).unwrap_or(1))
                                        .unwrap_or(0),
                                )
                                .unwrap_or(0);
                                if let Some(&col) = prim.get(pick) {
                                    cols.push(col);
                                }
                            }
                        }
                    }
                }

                cols.sort_unstable();
                cols.dedup();
                if cols.is_empty() {
                    return None;
                }

                Some(Destroy { banned, cols })
            }

            pub(crate) fn banned(&self) -> &BTreeSet<id::Id> {
                &self.banned
            }

            pub(crate) fn cols(&self) -> &[usize] {
                &self.cols
            }

            fn collect_group(
                board: &board::Board<'_>,
                gid: id::Id,
                out: &mut Vec<usize>,
                account: &mut account::Account<'_>,
            ) {
                if let Some(g) = board.index().group(gid) {
                    account.charge(u64::try_from(g.members().len()).unwrap_or(u64::MAX));
                    for &col in g.members() {
                        if board.value(col) > board.range(col).0 {
                            out.push(col);
                        }
                    }
                }
            }
        }
    }
}
mod move_set {
    //! Sweep close-group, single-variable shift and swap-group neighborhoods in canonical order, because combining local group deactivation, single-column reassignment and group replacement escapes single-variable local minima over non-monotone lazy families.

    use std::cmp::Reverse;

    use milp_core::control::work;
    use milp_core::index as table;

    use crate::heur::post::close::swap;
    use crate::heur::post::grouping::group::id;
    use crate::heur::post::objective::rank;
    use crate::heur::post::{self, account, board, close, mode};

    // Local descent and hold-aware consolidation over a `board::Board`.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct MoveSet;

    impl MoveSet {
        const MAX_DESCENT_ROUNDS: u32 = 64;
        const MAX_CONSOLIDATE_ROUNDS: u32 = 16;
        const MAX_INACTIVE_SHIFTS: usize = 16;

        // Runs local search in `kind` until no improving move exists, the round cap is hit, or
        // `ctx.account.check(limit)` signals stop; every accepted move updates `ctx.rank` and
        // `ctx.best_safe`.
        pub(crate) fn sweep<'i>(
            &self,
            board: &mut board::Board<'i>,
            kind: mode::Mode,
            limit: work::Units,
            ctx: &mut post::Context<'_, 'i, '_>,
        ) {
            let max_rounds = match kind {
                mode::Mode::Descent => MoveSet::MAX_DESCENT_ROUNDS,
                mode::Mode::Consolidate => MoveSet::MAX_CONSOLIDATE_ROUNDS,
            };
            let mut rounds = 0_u32;
            'sweep: while rounds < max_rounds && ctx.account.check(limit) {
                rounds = rounds.saturating_add(1);

                if close::Close.pass(board, kind, limit, ctx) {
                    continue 'sweep;
                }
                if !ctx.account.check(limit) {
                    break;
                }
                if self.try_single_shifts(board, kind, limit, ctx) {
                    continue 'sweep;
                }
                if kind == mode::Mode::Descent
                    && ctx.account.check(limit)
                    && swap::Swap.pass(
                        board,
                        ctx.rank,
                        ctx.best_safe,
                        limit,
                        ctx.scratch,
                        ctx.account,
                    )
                {
                    continue 'sweep;
                }

                break;
            }
        }

        // Updates the lexicographic reference and, when the candidate universally dominates the start
        // and outranks `best_safe` under the reference, replaces `best_safe`.
        pub(crate) fn consider_safe<'i>(
            board: &board::Board<'i>,
            rank: &mut rank::Rank,
            best_safe: &mut board::Board<'i>,
            account: &mut account::Account<'_>,
        ) {
            let cand = board.open_vals();
            rank.observe(cand);
            if rank.dominates_base(cand)
                && rank.compare_under_reference(cand, best_safe.open_vals())
                    == std::cmp::Ordering::Less
            {
                *best_safe = board.clone_metered(account);
            }
        }

        pub(crate) fn is_better(
            kind: mode::Mode,
            rank: &rank::Rank,
            cand: &[i128],
            cur: &[i128],
        ) -> bool {
            match kind {
                mode::Mode::Descent => cand < cur,
                mode::Mode::Consolidate => rank.better_consolidate(cand, cur),
            }
        }

        // Single-variable / single-group shift pass.
        fn try_single_shifts<'i>(
            &self,
            board: &mut board::Board<'i>,
            kind: mode::Mode,
            limit: work::Units,
            ctx: &mut post::Context<'_, 'i, '_>,
        ) -> bool {
            let rank = &mut *ctx.rank;
            let best_safe = &mut *ctx.best_safe;
            let scratch = &mut *ctx.scratch;
            let account = &mut *ctx.account;
            let index = board.index();
            let groups = index.groups();
            account.charge(u64::try_from(groups.values().len()).unwrap_or(u64::MAX));
            let group_costs: table::Vec<id::Id, i128> = groups
                .iter()
                .map(|(gid, _)| board.group_owned_first_cost(gid, account))
                .collect();

            let prim = index.primary_cols();
            account.charge(u64::try_from(prim.len()).unwrap_or(u64::MAX));
            let mut active_cols: Vec<(Reverse<i128>, Reverse<i64>, usize)> = prim
                .iter()
                .filter(|&&col| board.value(col) > board.range(col).0)
                .map(|&col| {
                    let g_cost = index
                        .col_groups(col)
                        .iter()
                        .filter_map(|&gid| group_costs.get(gid).copied())
                        .max()
                        .unwrap_or(0);
                    (
                        Reverse(g_cost),
                        Reverse(index.objective().primary_cost(col)),
                        col,
                    )
                })
                .collect();
            active_cols.sort_unstable();

            for (_, _, col) in active_cols {
                if !account.check(limit) {
                    return false;
                }
                scratch.copy_open(board.open_vals());
                let lo = board.range(col).0;
                let drop_amt = board.value(col).saturating_sub(lo);
                let cover_rows = index.col_cover_rows(col);

                if cover_rows.is_empty() {
                    let ok = trial::Trial.try_deltas(
                        board,
                        &[(col, -drop_amt)],
                        limit,
                        scratch,
                        account,
                        |c, b| MoveSet::is_better(kind, rank, c, b),
                    );
                    if ok {
                        MoveSet::consider_safe(board, rank, best_safe, account);
                        return true;
                    }
                    continue;
                }

                for &r in cover_rows {
                    if !account.check(limit) {
                        return false;
                    }
                    let terms = index.cover_row(r);
                    account.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    let Some(src_coeff) = terms.iter().find(|&&(c, _)| c == col).map(|&(_, a)| a)
                    else {
                        continue;
                    };
                    let mut inactive_tried = 0_usize;
                    for &(alt, alt_coeff) in terms {
                        if alt == col {
                            continue;
                        }
                        if !account.check(limit) {
                            return false;
                        }
                        let active_alt = index
                            .col_groups(alt)
                            .iter()
                            .any(|&gid| board.group_active(gid));
                        if kind == mode::Mode::Consolidate
                            && !active_alt
                            && !index.col_groups(alt).is_empty()
                        {
                            continue;
                        }
                        if !active_alt {
                            if inactive_tried >= MoveSet::MAX_INACTIVE_SHIFTS {
                                continue;
                            }
                            inactive_tried = inactive_tried.saturating_add(1);
                        }
                        let room = board.range(alt).1.saturating_sub(board.value(alt));
                        if room <= 0 {
                            continue;
                        }
                        let cover_lost = i128::from(src_coeff).saturating_mul(drop_amt);
                        let need = cover_lost
                            .unsigned_abs()
                            .div_ceil(u128::from(alt_coeff.unsigned_abs()));
                        let take = i128::try_from(need).unwrap_or(i128::MAX);
                        if take > room {
                            continue;
                        }
                        let ok = trial::Trial.try_deltas(
                            board,
                            &[(col, -drop_amt), (alt, take)],
                            limit,
                            scratch,
                            account,
                            |c, b| MoveSet::is_better(kind, rank, c, b),
                        );
                        if ok {
                            MoveSet::consider_safe(board, rank, best_safe, account);
                            return true;
                        }
                    }
                }
            }

            // In descent, also try raising inactive columns that may lower a non-monotone charge.
            if kind == mode::Mode::Descent {
                for &col in prim {
                    if !account.check(limit) {
                        return false;
                    }
                    account.charge(1);
                    let (lo, hi) = board.range(col);
                    let cur = board.value(col);
                    if cur >= hi || (!index.col_cover_rows(col).is_empty() && cur > lo) {
                        continue;
                    }
                    if index.col_families(col).is_empty()
                        && index.objective().primary_cost(col) >= 0
                    {
                        continue;
                    }
                    scratch.copy_open(board.open_vals());
                    let ok = trial::Trial.try_deltas(
                        board,
                        &[(col, 1)],
                        limit,
                        scratch,
                        account,
                        |c, b| c < b,
                    );
                    if ok {
                        MoveSet::consider_safe(board, rank, best_safe, account);
                        return true;
                    }
                }
            }

            false
        }
    }

    pub(crate) mod trial {
        use milp_core::control::work;

        use crate::heur::post::board::scratch;
        use crate::heur::post::{account, board, repair};

        // Tentative move execution, coupled/lazy completion and exact rollback over `board::Board`.
        #[derive(Clone, Copy, Debug, Default)]
        pub(crate) struct Trial;

        impl Trial {
            // Attempts primary column deltas `(col, signed_delta)`, runs Repair, checks proven holds and
            // commits only when `accept(&new_open, &cur_open)` returns true; otherwise rolls back cleanly.
            pub(crate) fn try_deltas(
                &self,
                board: &mut board::Board<'_>,
                deltas: &[(usize, i128)],
                limit: work::Units,
                scratch: &mut scratch::Scratch,
                account: &mut account::Account<'_>,
                accept: impl FnOnce(&[i128], &[i128]) -> bool,
            ) -> bool {
                let mark = board.mark();
                if !self.apply_deltas(board, deltas, scratch) {
                    board.undo_to(mark, account);
                    return false;
                }
                if board.mark() == mark {
                    return false;
                }

                if !self.complete_from_mark(board, mark, limit, scratch, account) {
                    board.undo_to(mark, account);
                    return false;
                }
                if !accept(&scratch.eval.new_open, &scratch.eval.cur_open) {
                    board.undo_to(mark, account);
                    return false;
                }

                board.commit(&scratch.eval.new_holds, &scratch.eval.new_open);

                true
            }

            // Evaluates a tentative state modified since `mark` into `scratch.eval.new_holds`/
            // `scratch.eval.new_open`, always flushing Place touches into `account` on both success
            // and failure.
            pub(crate) fn complete_from_mark(
                &self,
                board: &mut board::Board<'_>,
                mark: usize,
                limit: work::Units,
                scratch: &mut scratch::Scratch,
                account: &mut account::Account<'_>,
            ) -> bool {
                let ok = repair::Repair.run(board, mark, limit, scratch, account)
                    && self.fill_deltas_since(board, mark, scratch)
                    && {
                        let (holds_ok, obj_read) = board.index().objective().eval_deltas_into(
                            board.hold_vals(),
                            board.open_vals(),
                            &scratch.eval.deltas,
                            &mut scratch.eval.new_holds,
                            &mut scratch.eval.new_open,
                        );
                        account.charge(obj_read);
                        holds_ok
                    };
                board.flush_touched(account);

                ok
            }

            fn apply_deltas(
                &self,
                board: &mut board::Board<'_>,
                deltas: &[(usize, i128)],
                scratch: &mut scratch::Scratch,
            ) -> bool {
                match deltas {
                    [] => false,
                    &[(col, delta)] => delta != 0 && self.apply_one(board, col, delta),
                    &[(c0, d0), (c1, d1)] if c0 == c1 => {
                        let Some(sum) = d0.checked_add(d1) else {
                            return false;
                        };
                        sum != 0 && self.apply_one(board, c0, sum)
                    }
                    &[(c0, d0), (c1, d1)] => {
                        if d0 != 0 && !self.apply_one(board, c0, d0) {
                            return false;
                        }
                        if d1 != 0 && !self.apply_one(board, c1, d1) {
                            return false;
                        }

                        true
                    }
                    _ => {
                        scratch.eval.combined.clear();
                        for &(col, delta) in deltas {
                            if delta != 0 {
                                scratch.eval.combined.push((col, delta));
                            }
                        }
                        if scratch.eval.combined.is_empty() {
                            return false;
                        }
                        scratch.eval.combined.sort_unstable_by_key(|&(c, _)| c);
                        let mut write = 0_usize;
                        for read in 0..scratch.eval.combined.len() {
                            let Some(&(col, delta)) = scratch.eval.combined.get(read) else {
                                return false;
                            };
                            if write > 0
                                && let Some((prev_col, prev_delta)) =
                                    scratch.eval.combined.get_mut(write.saturating_sub(1))
                                && *prev_col == col
                            {
                                let Some(sum) = prev_delta.checked_add(delta) else {
                                    return false;
                                };
                                *prev_delta = sum;
                                continue;
                            }
                            if let Some(slot) = scratch.eval.combined.get_mut(write) {
                                *slot = (col, delta);
                            }
                            write = write.saturating_add(1);
                        }
                        scratch.eval.combined.truncate(write);
                        for idx in 0..scratch.eval.combined.len() {
                            let Some(&(col, delta)) = scratch.eval.combined.get(idx) else {
                                return false;
                            };
                            if delta != 0 && !self.apply_one(board, col, delta) {
                                return false;
                            }
                        }

                        true
                    }
                }
            }

            fn apply_one(&self, board: &mut board::Board<'_>, col: usize, delta: i128) -> bool {
                let Some(target) = board.value(col).checked_add(delta) else {
                    return false;
                };

                board.set_col(col, target)
            }

            fn fill_deltas_since(
                &self,
                board: &board::Board<'_>,
                mark: usize,
                scratch: &mut scratch::Scratch,
            ) -> bool {
                let epoch = scratch.next_col_gen();
                scratch.eval.deltas.clear();
                for &(col, before) in board.trail_since(mark) {
                    if scratch.record_col_orig(epoch, col, before) {
                        scratch.eval.deltas.push((col, 0));
                    }
                }
                let mut write = 0_usize;
                for read in 0..scratch.eval.deltas.len() {
                    let Some(&(col, _)) = scratch.eval.deltas.get(read) else {
                        return false;
                    };
                    let orig = scratch.col_orig(col);
                    let Some(diff) = board.value(col).checked_sub(orig) else {
                        return false;
                    };
                    if diff != 0 {
                        if let Some(slot) = scratch.eval.deltas.get_mut(write) {
                            *slot = (col, diff);
                        }
                        write = write.saturating_add(1);
                    }
                }
                scratch.eval.deltas.truncate(write);

                true
            }
        }
    }
}
mod objective {
    //! Keep the exact column-wise coefficients of proven-hold levels and open levels, because post-schedule candidate moves change a handful of columns and can update every level's exact i128 objective value in O(moved * levels) into reusable buffers.

    use milp_core::model::{level, problem, value};
    use milp_core::space::hold;

    use crate::heur::post::loosened;

    // Exact objective metadata for the proven prefix holds and the open suffix levels.
    #[derive(Clone, Debug)]
    pub(crate) struct Objective {
        hold_offsets: Vec<i128>,
        hold_limits: Vec<value::Value>,
        hold_terms: Vec<Vec<(usize, i64)>>,
        open_offsets: Vec<i128>,
        open_rules: Vec<level::Rule>,
        open_terms: Vec<Vec<(usize, i64)>>,
        col_hold_terms: Vec<Vec<(usize, i64)>>,
        col_open_terms: Vec<Vec<(usize, i64)>>,
        col_primary_cost: Vec<i64>,
        loosened: loosened::Loosened,
    }

    impl Objective {
        pub(crate) fn new(
            problem: &problem::MipProblem,
            proven_holds: &[hold::Hold],
            open_rules: &[(level::Id, level::Rule)],
        ) -> Option<(Objective, u64)> {
            let width = problem.columns().len();
            let mut read = 0_u64;

            let mut hold_offsets = Vec::with_capacity(proven_holds.len());
            let mut hold_limits = Vec::with_capacity(proven_holds.len());
            let mut hold_terms = Vec::with_capacity(proven_holds.len());
            let mut col_hold_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); width];
            for (h_idx, held) in proven_holds.iter().enumerate() {
                let lvl = problem.objectives().level(held.level())?;
                let obj = problem.objectives().objective(lvl.objective())?;
                let terms: Vec<(usize, i64)> = obj
                    .terms()
                    .iter()
                    .map(|(col, coeff)| (col.slot(), *coeff))
                    .collect();
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                for &(slot, coeff) in &terms {
                    if let Some(list) = col_hold_terms.get_mut(slot) {
                        list.push((h_idx, coeff));
                    }
                }
                hold_offsets.push(lvl.offset());
                hold_limits.push(held.limit());
                hold_terms.push(terms);
            }

            let mut open_offsets = Vec::with_capacity(open_rules.len());
            let mut rules = Vec::with_capacity(open_rules.len());
            let mut open_terms = Vec::with_capacity(open_rules.len());
            let mut col_open_terms: Vec<Vec<(usize, i64)>> = vec![Vec::new(); width];
            for (o_idx, &(level_id, r)) in open_rules.iter().enumerate() {
                let lvl = problem.objectives().level(level_id)?;
                let obj = problem.objectives().objective(lvl.objective())?;
                let terms: Vec<(usize, i64)> = obj
                    .terms()
                    .iter()
                    .map(|(col, coeff)| (col.slot(), *coeff))
                    .collect();
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                for &(slot, coeff) in &terms {
                    if let Some(list) = col_open_terms.get_mut(slot) {
                        list.push((o_idx, coeff));
                    }
                }
                open_offsets.push(lvl.offset());
                rules.push(r);
                open_terms.push(terms);
            }

            // Choose steering costs from the first open level that prices each column.
            let mut col_primary_cost = vec![0_i64; width];
            for terms in &open_terms {
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                for &(slot, coeff) in terms {
                    if let Some(entry) = col_primary_cost.get_mut(slot)
                        && *entry == 0
                        && coeff != 0
                    {
                        *entry = coeff;
                    }
                }
            }

            let has_loosened = rules
                .iter()
                .take(rules.len().saturating_sub(1))
                .any(|r| match *r {
                    level::Rule::Exact => false,
                    level::Rule::Tolerance {
                        numerator,
                        denominator,
                    } => denominator > 0 && numerator > 0,
                    level::Rule::Absolute { amount } => amount > 0,
                });
            let loosened = match has_loosened {
                true => loosened::Loosened::Loosened,
                false => loosened::Loosened::Exact,
            };

            Some((
                Objective {
                    hold_offsets,
                    hold_limits,
                    hold_terms,
                    open_offsets,
                    open_rules: rules,
                    open_terms,
                    col_hold_terms,
                    col_open_terms,
                    col_primary_cost,
                    loosened,
                },
                read,
            ))
        }

        pub(crate) fn hold_len(&self) -> usize {
            self.hold_limits.len()
        }

        pub(crate) fn open_rules(&self) -> &[level::Rule] {
            &self.open_rules
        }

        pub(crate) fn hold_limits(&self) -> &[value::Value] {
            &self.hold_limits
        }

        pub(crate) fn loosened(&self) -> loosened::Loosened {
            self.loosened
        }

        pub(crate) fn primary_cost(&self, column: usize) -> i64 {
            self.col_primary_cost.get(column).copied().unwrap_or(0)
        }

        pub(crate) fn first_open_cost(&self, column: usize) -> i64 {
            self.col_open_terms
                .get(column)
                .and_then(|terms| terms.iter().find(|(lvl, _)| *lvl == 0).map(|(_, c)| *c))
                .unwrap_or(0)
        }

        // Evaluates all hold and open objectives in exact i128, returning values and exact term reads.
        pub(crate) fn eval_all(&self, values: &[i128]) -> (Option<(Vec<i128>, Vec<i128>)>, u64) {
            let mut read = 0_u64;
            let mut holds = Vec::with_capacity(self.hold_terms.len());
            for (terms, &offset) in self.hold_terms.iter().zip(&self.hold_offsets) {
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let Some(val) = Objective::sum_terms(terms, offset, values) else {
                    return (None, read);
                };
                holds.push(val);
            }
            let mut open = Vec::with_capacity(self.open_terms.len());
            for (terms, &offset) in self.open_terms.iter().zip(&self.open_offsets) {
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let Some(val) = Objective::sum_terms(terms, offset, values) else {
                    return (None, read);
                };
                open.push(val);
            }

            (Some((holds, open)), read)
        }

        // Computes updated hold and open objective values into `out_holds`/`out_open` in exact
        // checked i128, returning whether all sums succeeded and met proven holds plus exact reads.
        pub(crate) fn eval_deltas_into(
            &self,
            base_holds: &[i128],
            base_open: &[i128],
            deltas: &[(usize, i128)],
            out_holds: &mut Vec<i128>,
            out_open: &mut Vec<i128>,
        ) -> (bool, u64) {
            out_holds.clear();
            out_holds.extend_from_slice(base_holds);
            out_open.clear();
            out_open.extend_from_slice(base_open);
            let mut read = 0_u64;
            for &(slot, delta) in deltas {
                if delta == 0 {
                    continue;
                }
                if let Some(terms) = self.col_hold_terms.get(slot) {
                    read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    for &(h_idx, coeff) in terms {
                        let Some(entry) = out_holds.get_mut(h_idx) else {
                            return (false, read);
                        };
                        let Some(term) = i128::from(coeff).checked_mul(delta) else {
                            return (false, read);
                        };
                        let Some(next) = entry.checked_add(term) else {
                            return (false, read);
                        };
                        *entry = next;
                    }
                }
                if let Some(terms) = self.col_open_terms.get(slot) {
                    read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                    for &(o_idx, coeff) in terms {
                        let Some(entry) = out_open.get_mut(o_idx) else {
                            return (false, read);
                        };
                        let Some(term) = i128::from(coeff).checked_mul(delta) else {
                            return (false, read);
                        };
                        let Some(next) = entry.checked_add(term) else {
                            return (false, read);
                        };
                        *entry = next;
                    }
                }
            }
            let holds_ok = out_holds
                .iter()
                .zip(&self.hold_limits)
                .all(|(&val, &limit)| value::Value::from(val) <= limit);

            (holds_ok, read)
        }

        fn sum_terms(terms: &[(usize, i64)], offset: i128, values: &[i128]) -> Option<i128> {
            terms.iter().try_fold(offset, |sum, &(slot, coeff)| {
                let val = values.get(slot).copied()?;
                sum.checked_add(i128::from(coeff).checked_mul(val)?)
            })
        }
    }

    pub(crate) mod rank {
        use std::cmp::Ordering;

        use milp_core::model::{level, value};

        // Dominance gate and hold-aware ranking over the open levels `first_open..L`.
        #[derive(Clone, Debug)]
        pub(crate) struct Rank {
            order: level::Order,
            rules: Vec<level::Rule>,
            base: Vec<value::Value>,
            reference: Vec<i128>,
        }

        impl Rank {
            pub(crate) fn new(
                order: level::Order,
                rules: Vec<level::Rule>,
                base_open: &[i128],
            ) -> Rank {
                let base = base_open.iter().copied().map(value::Value::from).collect();

                Rank {
                    order,
                    rules,
                    base,
                    reference: base_open.to_vec(),
                }
            }

            // Updates the lexicographically best open-level reference seen so far.
            pub(crate) fn observe(&mut self, cand: &[i128]) {
                if cand < self.reference.as_slice() {
                    self.reference.clear();
                    self.reference.extend_from_slice(cand);
                }
            }

            // Whether `cand` universally dominates the starting incumbent under the caller's order.
            pub(crate) fn dominates_base(&self, cand: &[i128]) -> bool {
                let values: Vec<value::Value> =
                    cand.iter().copied().map(value::Value::from).collect();

                level::Rule::dominates(&self.rules, &values, &self.base, self.order)
                    .unwrap_or(false)
            }

            // Compares two open-level vectors under the current reference's holds: a vector satisfying
            // more prefix holds around `self.reference` ranks ahead; at the first failing level (or the
            // last level when all prefix holds are met), compare from that level onward, then earlier
            // levels as tie-breakers.
            pub(crate) fn compare_under_reference(&self, a: &[i128], b: &[i128]) -> Ordering {
                let fa = self.first_outside(a);
                let fb = self.first_outside(b);
                if fa != fb {
                    return fb.cmp(&fa);
                }
                for (&va, &vb) in a.iter().skip(fa).zip(b.iter().skip(fb)) {
                    let ord = va.cmp(&vb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                for (&va, &vb) in a.iter().take(fa).zip(b.iter().take(fb)) {
                    let ord = va.cmp(&vb);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }

                Ordering::Equal
            }

            // Whether `cand` strictly improves `cur` during hold-aware consolidation.
            pub(crate) fn better_consolidate(&self, cand: &[i128], cur: &[i128]) -> bool {
                self.compare_under_reference(cand, cur) == Ordering::Less
            }

            // First level `i < len - 1` where `cand[i]` exceeds `hold(reference[i])`, or `len - 1` when
            // every prefix level stays inside its hold around `self.reference`.
            fn first_outside(&self, cand: &[i128]) -> usize {
                let last = self.rules.len().saturating_sub(1);
                for (i, ((&r, &c), &ref_v)) in self
                    .rules
                    .iter()
                    .zip(cand)
                    .zip(&self.reference)
                    .enumerate()
                    .take(last)
                {
                    let limit = match r.monotone() {
                        true => r
                            .hold(value::Value::from(ref_v))
                            .ok()
                            .unwrap_or(value::Value::from(ref_v)),
                        false => value::Value::from(ref_v),
                    };
                    if value::Value::from(c) > limit {
                        return i;
                    }
                }

                last
            }
        }
    }
}
mod repair {
    //! Orchestrate coupled unary/opener repair, fixed-point lazy-family evaluation, auxiliary row repair and touched-row verification in sequence, because each stage is an independent exact-i128 pass over Place and LazyFamily.

    use milp_core::control::work;

    use crate::heur::improvement::place;
    use crate::heur::post::board::scratch;
    use crate::heur::post::unary::aux;
    use crate::heur::post::{account, board, scope};

    // Coupled-column repair and post-evaluation row verification over `board::Board`.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct Repair;

    impl Repair {
        // Runs coupled repair, fixed-point lazy-family evaluation and post-evaluation row checks over
        // all columns changed since `mark`.
        pub(crate) fn run<'i>(
            &self,
            board: &mut board::Board<'i>,
            mark: usize,
            limit: work::Units,
            scratch: &mut scratch::Scratch,
            account: &mut account::Account<'_>,
        ) -> bool {
            if !self.coupled(board, mark, limit, scratch, account) {
                return false;
            }
            if !family::Family.run(board, mark, limit, scratch, account) {
                return false;
            }

            self.post(board, mark, limit, scratch, account)
        }

        // Repairs unary encodings, opener binaries and auxiliary non-owned rows for moved columns.
        fn coupled(
            &self,
            board: &mut board::Board<'_>,
            mark: usize,
            limit: work::Units,
            scratch: &mut scratch::Scratch,
            account: &mut account::Account<'_>,
        ) -> bool {
            let index = board.index();
            scratch.repair.moved_cols.clear();
            for &(col, _) in board.trail_since(mark) {
                scratch.repair.moved_cols.push(col);
            }
            scratch.repair.moved_cols.sort_unstable();
            scratch.repair.moved_cols.dedup();

            // 1. Sync unary binary blocks for every moved driver column.
            scratch.repair.unary_ids.clear();
            for &col in &scratch.repair.moved_cols {
                scratch
                    .repair
                    .unary_ids
                    .extend(index.col_unaries(col).iter().copied());
            }
            scratch.repair.unary_ids.sort_unstable();
            scratch.repair.unary_ids.dedup();
            for &u_idx in &scratch.repair.unary_ids {
                if !account.check(limit) {
                    return false;
                }
                let Some(block) = index.unaries().get(u_idx) else {
                    continue;
                };
                account.charge(
                    u64::try_from(block.drivers().len().saturating_add(block.binaries().len()))
                        .unwrap_or(u64::MAX),
                );
                let Some(sum) = block.drivers().iter().try_fold(0_i128, |acc, &(c, a)| {
                    acc.checked_add(i128::from(a).checked_mul(board.value(c))?)
                }) else {
                    return false;
                };
                let bins = block.binaries();
                if sum < 0 || sum > i128::try_from(bins.len()).unwrap_or(i128::MAX) {
                    return false;
                }
                for (pos, &bin) in bins.iter().enumerate() {
                    let want = i128::from(i128::try_from(pos).unwrap_or(i128::MAX) < sum);
                    if !board.set_col(bin, want) {
                        return false;
                    }
                }
            }

            // 2. Sync opener binaries whose gated columns changed.
            scratch.repair.opener_ids.clear();
            for &col in &scratch.repair.moved_cols {
                scratch
                    .repair
                    .opener_ids
                    .extend(index.col_openers(col).iter().copied());
            }
            scratch.repair.opener_ids.sort_unstable();
            scratch.repair.opener_ids.dedup();
            for &op in &scratch.repair.opener_ids {
                if !account.check(limit) {
                    return false;
                }
                let op_rows = board.rows_of(op);
                account.charge(u64::try_from(op_rows.len()).unwrap_or(u64::MAX));
                let needs_open = op_rows
                    .iter()
                    .any(|&(r, a)| a < 0 && !index.row_has_owned(r) && board.shortfall(r) < 0);
                if needs_open && board.value(op) == 0 {
                    if !board.set_col(op, 1) {
                        return false;
                    }
                } else if !needs_open && board.value(op) > 0 {
                    let groups = index.col_groups(op);
                    account.charge(u64::try_from(groups.len()).unwrap_or(u64::MAX));
                    let still_used = groups.iter().any(|&gid| {
                        index.group(gid).is_some_and(|g| g.opener() == Some(op))
                            && board.group_active_members(gid) > 0
                    });
                    if !still_used {
                        let cur = board.value(op);
                        account.charge(u64::try_from(op_rows.len()).unwrap_or(u64::MAX));
                        let can_close = op_rows.iter().all(|&(r, a)| {
                            if index.row_has_owned(r) {
                                return true;
                            }
                            let after = board
                                .activity(r)
                                .saturating_sub(i128::from(a).saturating_mul(cur));
                            place::Place::short(after, board.side(r)) == 0
                        });
                        if can_close && !board.set_col(op, 0) {
                            return false;
                        }
                    }
                }
            }

            // 3. Repair any broken non-owned auxiliary rows (e.g., indicator rows).
            aux::Aux.run(board, mark, scope::Scope::NonOwned, limit, scratch, account)
        }

        // Post-evaluation row check and auxiliary repair (e.g. indicator binaries or defining totals).
        fn post<'i>(
            &self,
            board: &mut board::Board<'i>,
            mark: usize,
            limit: work::Units,
            scratch: &mut scratch::Scratch,
            account: &mut account::Account<'_>,
        ) -> bool {
            let aux_mark = board.mark();
            if !aux::Aux.run(board, mark, scope::Scope::All, limit, scratch, account) {
                return false;
            }
            if board.mark() > aux_mark {
                let index = board.index();
                let touches_family = board.trail_since(aux_mark).iter().any(|&(col, _)| {
                    !index.col_families(col).is_empty() || !index.owned_families(col).is_empty()
                });
                if touches_family && !family::Family.run(board, aux_mark, limit, scratch, account) {
                    return false;
                }
            }

            self.touched_feasible(board, mark, scratch, account)
        }

        fn touched_feasible(
            &self,
            board: &board::Board<'_>,
            mark: usize,
            scratch: &mut scratch::Scratch,
            account: &mut account::Account<'_>,
        ) -> bool {
            let epoch = scratch.next_row_gen();
            let mut scanned = 0_u64;
            for &(col, _) in board.trail_since(mark) {
                for &(row, _) in board.rows_of(col) {
                    scanned = scanned.saturating_add(1);
                    if scratch.visit_row(epoch, row) && board.shortfall(row) != 0 {
                        account.charge(scanned);
                        return false;
                    }
                }
            }
            account.charge(scanned);

            true
        }
    }

    pub(crate) mod family {
        use milp_core::control::work;
        use milp_core::space::{lazy, point};

        use crate::heur::post::board::scratch;
        use crate::heur::post::{account, board, shared};

        // Bounded fixed-point lazy-family evaluator over a tentatively modified `board::Board`.
        #[derive(Clone, Copy, Debug, Default)]
        pub(crate) struct Family;

        impl Family {
            const MAX_FIXED_POINT: usize = 8;

            // Evaluates all lazy families dirtied since `mark`: owning families first to a fixed point
            // (capped at `MAX_FIXED_POINT` passes), then refusal-only families and any shared-owned
            // families in ascending index order. Checks `account.check(limit)` before every evaluation.
            pub(crate) fn run<'i>(
                &self,
                board: &mut board::Board<'i>,
                mark: usize,
                limit: work::Units,
                scratch: &mut scratch::Scratch,
                account: &mut account::Account<'_>,
            ) -> bool {
                let index = board.index();
                let families = index.problem().families();
                if families.is_empty() {
                    return true;
                }
                scratch.families.dirty_owning.clear();
                scratch.families.dirty_check.clear();
                scratch.families.modified_shared.clear();
                for &(col, _) in board.trail_since(mark) {
                    for &f_idx in index.col_families(col) {
                        if let Some(fam) = families.iter().nth(f_idx) {
                            match fam.owned().is_empty() {
                                true => scratch.families.dirty_check.push(f_idx),
                                false => scratch.families.dirty_owning.push(f_idx),
                            }
                        }
                    }
                    // Defense-in-depth: any mutation of an owned column re-dirties its owning families.
                    let owners = index.owned_families(col);
                    for &f_idx in owners {
                        scratch.families.dirty_owning.push(f_idx);
                    }
                    if index.shared() == shared::Shared::Overlapping && owners.len() > 1 {
                        scratch
                            .families
                            .modified_shared
                            .extend(owners.iter().copied());
                    }
                }
                if scratch.families.dirty_owning.is_empty()
                    && scratch.families.dirty_check.is_empty()
                    && scratch.families.modified_shared.is_empty()
                {
                    return true;
                }

                for _ in 0..Family::MAX_FIXED_POINT {
                    if scratch.families.dirty_owning.is_empty() {
                        break;
                    }
                    scratch.families.dirty_owning.sort_unstable();
                    scratch.families.dirty_owning.dedup();
                    std::mem::swap(
                        &mut scratch.families.batch,
                        &mut scratch.families.dirty_owning,
                    );
                    scratch.families.dirty_owning.clear();

                    let owned_buf = &mut scratch.eval.owned_buf;
                    let batch = &scratch.families.batch;
                    let dirty_owning = &mut scratch.families.dirty_owning;
                    let dirty_check = &mut scratch.families.dirty_check;
                    let modified_shared = &mut scratch.families.modified_shared;

                    for &f_idx in batch {
                        if !account.check(limit) {
                            return false;
                        }
                        let Some(family) = families.iter().nth(f_idx) else {
                            continue;
                        };
                        let owned = family.owned();
                        if owned.is_empty() {
                            dirty_check.push(f_idx);
                            continue;
                        }
                        let Some(out) = owned_buf.get_mut(..owned.len()) else {
                            return false;
                        };
                        let mut fam_meter = work::Meter::default();
                        let status =
                            family.evaluate_owned(board.values_slice(), out, &mut fam_meter);
                        account.charge_family(&fam_meter, 1);
                        if status != lazy::Evaluated::Counted {
                            return false;
                        }
                        for (col, &val) in owned.iter().zip(out.iter()) {
                            let slot = col.slot();
                            let wide = i128::from(val);
                            if board.value(slot) != wide {
                                if !board.set_col(slot, wide) {
                                    return false;
                                }
                                for &dep in index.col_families(slot) {
                                    if let Some(dep_fam) = families.iter().nth(dep) {
                                        match dep_fam.owned().is_empty() {
                                            true => dirty_check.push(dep),
                                            false => dirty_owning.push(dep),
                                        }
                                    }
                                }
                                if index.shared() == shared::Shared::Overlapping
                                    && index.owned_families(slot).len() > 1
                                {
                                    modified_shared
                                        .extend(index.owned_families(slot).iter().copied());
                                }
                            }
                        }
                    }
                }
                if !scratch.families.dirty_owning.is_empty() {
                    return false;
                }

                if !scratch.families.dirty_check.is_empty()
                    || !scratch.families.modified_shared.is_empty()
                {
                    if !account.check(limit) {
                        return false;
                    }
                    scratch.families.dirty_check.sort_unstable();
                    scratch.families.dirty_check.dedup();
                    scratch.families.modified_shared.sort_unstable();
                    scratch.families.modified_shared.dedup();
                    let values = board.values_slice();
                    account.charge(u64::try_from(values.len()).unwrap_or(u64::MAX));
                    let pt = point::Point::new(values.to_vec());

                    for &f_idx in &scratch.families.dirty_check {
                        if !account.check(limit) {
                            return false;
                        }
                        if let Some(family) = families.iter().nth(f_idx) {
                            let mut fam_meter = work::Meter::default();
                            let checked = family.check(&pt, &mut fam_meter);
                            account.charge_family(&fam_meter, 1);
                            if checked != lazy::Verdict::Holds {
                                return false;
                            }
                        }
                    }
                    for &f_idx in &scratch.families.modified_shared {
                        if !account.check(limit) {
                            return false;
                        }
                        if let Some(family) = families.iter().nth(f_idx) {
                            let mut fam_meter = work::Meter::default();
                            let checked = family.check(&pt, &mut fam_meter);
                            account.charge_family(&fam_meter, 1);
                            if checked != lazy::Verdict::Holds {
                                return false;
                            }
                        }
                    }
                }

                true
            }
        }
    }
}
mod unary {
    //! Detect generic unary binary decomposition equalities and their ordering rows from the linear matrix alone, because moving an integer column must keep any coupled unit-binary encoding feasible and canonical before lazy-family evaluation.

    use std::collections::{BTreeMap, BTreeSet};

    use milp_core::model::{column, problem};
    use milp_simplex::row;

    // One equality row `sum_{b in binaries} b == sum_{(c, a) in drivers} a * c` where every column in
    // `binaries` is a [0, 1] integer binary ordered so `binaries[k + 1] <= binaries[k]` whenever
    // ordering rows exist in the problem.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Unary {
        binaries: Vec<usize>,
        drivers: Vec<(usize, i64)>,
    }

    impl Unary {
        pub(crate) fn binaries(&self) -> &[usize] {
            &self.binaries
        }

        pub(crate) fn drivers(&self) -> &[(usize, i64)] {
            &self.drivers
        }

        // Detects unary decomposition equalities across `problem`, returning the blocks, a per-column
        // mask of unary binaries, a per-driver list of block indices, and the entries read.
        pub(crate) fn detect(
            problem: &problem::MipProblem,
            is_owned: &[bool],
        ) -> (Vec<Unary>, Vec<bool>, Vec<Vec<usize>>, u64) {
            let width = problem.columns().len();
            let is_binary: Vec<bool> = problem
                .columns()
                .iter()
                .map(|(id, listed)| {
                    !is_owned.get(id.slot()).copied().unwrap_or(false)
                        && listed.integrality() == column::Integrality::Integer
                        && listed.bounds().lower() == 0
                        && listed.bounds().upper() == 1
                })
                .collect();

            // Collect ordering edges `later - earlier <= 0` (`later <= earlier`) between binaries.
            let mut pred: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let mut read = u64::try_from(width).unwrap_or(u64::MAX);
            for (_, row) in problem.rows().iter() {
                read = read.saturating_add(1);
                if row.range() != row::Range::AtMost(0) || row.terms().len() != 2 {
                    continue;
                }
                read = read.saturating_add(2);
                let (Some(&(c0, a0)), Some(&(c1, a1))) = (row.terms().first(), row.terms().get(1))
                else {
                    continue;
                };
                let (s0, s1) = (c0.slot(), c1.slot());
                if !is_binary.get(s0).copied().unwrap_or(false)
                    || !is_binary.get(s1).copied().unwrap_or(false)
                {
                    continue;
                }
                match (a0, a1) {
                    (1, -1) => pred.entry(s0).or_default().push(s1),
                    (-1, 1) => pred.entry(s1).or_default().push(s0),
                    _ => {}
                }
            }

            let mut unaries = Vec::new();
            let mut is_unary_aux = vec![false; width];
            let mut col_unaries = vec![Vec::new(); width];

            for (_, row) in problem.rows().iter() {
                if row.range() != row::Range::Equal(0) {
                    continue;
                }
                let terms = row.terms();
                read = read.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                if terms.len() < 2 {
                    continue;
                }
                if terms
                    .iter()
                    .any(|(col, _)| is_owned.get(col.slot()).copied().unwrap_or(false))
                {
                    continue;
                }

                let mut pos_bins = Vec::new();
                let mut neg_bins = Vec::new();
                let mut pos_other = Vec::new();
                let mut neg_other = Vec::new();
                let mut valid = true;
                for &(col, coeff) in terms {
                    let slot = col.slot();
                    let bin = is_binary.get(slot).copied().unwrap_or(false);
                    match coeff {
                        1 if bin => pos_bins.push(slot),
                        -1 if bin => neg_bins.push(slot),
                        c if c > 0 => pos_other.push((slot, c)),
                        c if c < 0 => {
                            let Some(pos) = c.checked_neg() else {
                                valid = false;
                                break;
                            };
                            neg_other.push((slot, pos));
                        }
                        _ => {}
                    }
                }
                if !valid {
                    continue;
                }

                // Pick the side whose terms are all unit binaries and whose opposite side drives them.
                let candidate =
                    if pos_other.is_empty() && !pos_bins.is_empty() && !neg_other.is_empty() {
                        let mut drivers = neg_other;
                        drivers.extend(neg_bins.into_iter().map(|slot| (slot, 1)));
                        Some((pos_bins, drivers))
                    } else if neg_other.is_empty() && !neg_bins.is_empty() && !pos_other.is_empty()
                    {
                        let mut drivers = pos_other;
                        drivers.extend(pos_bins.into_iter().map(|slot| (slot, 1)));
                        Some((neg_bins, drivers))
                    } else if pos_other.is_empty()
                        && neg_other.is_empty()
                        && pos_bins.len() >= 2
                        && neg_bins.len() == 1
                    {
                        let drivers: Vec<(usize, i64)> =
                            neg_bins.into_iter().map(|slot| (slot, 1)).collect();
                        Some((pos_bins, drivers))
                    } else if pos_other.is_empty()
                        && neg_other.is_empty()
                        && neg_bins.len() >= 2
                        && pos_bins.len() == 1
                    {
                        let drivers: Vec<(usize, i64)> =
                            pos_bins.into_iter().map(|slot| (slot, 1)).collect();
                        Some((neg_bins, drivers))
                    } else {
                        None
                    };

                let Some((raw_bins, mut drivers)) = candidate else {
                    continue;
                };
                // Do not assign a binary column to two distinct unary blocks.
                if raw_bins
                    .iter()
                    .any(|slot| is_unary_aux.get(*slot).copied().unwrap_or(true))
                {
                    continue;
                }
                // Only treat a single-binary equality as unary when the driver is non-binary or
                // multi-term; otherwise it is an ordinary linking row between two binaries.
                if raw_bins.len() == 1
                    && drivers.len() == 1
                    && drivers.first().is_some_and(|(s, a)| {
                        *a == 1 && is_binary.get(*s).copied().unwrap_or(false)
                    })
                {
                    continue;
                }

                let ordered = Unary::order_chain(&raw_bins, &pred);
                drivers.sort_unstable_by_key(|(slot, _)| *slot);
                let idx = unaries.len();
                for &slot in &ordered {
                    if let Some(flag) = is_unary_aux.get_mut(slot) {
                        *flag = true;
                    }
                }
                for &(slot, _) in &drivers {
                    if let Some(list) = col_unaries.get_mut(slot) {
                        list.push(idx);
                    }
                }
                unaries.push(Unary {
                    binaries: ordered,
                    drivers,
                });
            }

            (unaries, is_unary_aux, col_unaries, read)
        }

        // Topologically orders `bins` so any `later <= earlier` ordering edge puts `earlier` first,
        // breaking ties by canonical column slot.
        fn order_chain(bins: &[usize], pred: &BTreeMap<usize, Vec<usize>>) -> Vec<usize> {
            let members: BTreeSet<usize> = bins.iter().copied().collect();
            let mut indegree: BTreeMap<usize, usize> = members.iter().map(|&b| (b, 0)).collect();
            let mut nexts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &later in &members {
                if let Some(earliers) = pred.get(&later) {
                    for &earlier in earliers {
                        if members.contains(&earlier) && earlier != later {
                            nexts.entry(earlier).or_default().push(later);
                            if let Some(deg) = indegree.get_mut(&later) {
                                *deg = deg.saturating_add(1);
                            }
                        }
                    }
                }
            }
            let mut ready: BTreeSet<usize> = indegree
                .iter()
                .filter_map(|(&b, &deg)| (deg == 0).then_some(b))
                .collect();
            let mut ordered = Vec::with_capacity(members.len());
            while let Some(b) = ready.pop_first() {
                ordered.push(b);
                if let Some(children) = nexts.get(&b) {
                    for &child in children {
                        if let Some(deg) = indegree.get_mut(&child) {
                            *deg = deg.saturating_sub(1);
                            if *deg == 0 {
                                ready.insert(child);
                            }
                        }
                    }
                }
            }
            if ordered.len() < members.len() {
                for b in members {
                    if !ordered.contains(&b) {
                        ordered.push(b);
                    }
                }
            }

            ordered
        }
    }

    pub(crate) mod aux {
        use milp_core::control::work;

        use crate::heur::improvement::place;
        use crate::heur::post::board::scratch;
        use crate::heur::post::grouping::role::kind;
        use crate::heur::post::{account, board, scope};

        // Auxiliary row repair over broken rows touched since a board mark.
        #[derive(Clone, Copy, Debug, Default)]
        pub(crate) struct Aux;

        impl Aux {
            const MAX_STEPS: usize = 32;

            pub(crate) fn run(
                &self,
                board: &mut board::Board<'_>,
                mark: usize,
                scope: scope::Scope,
                limit: work::Units,
                scratch: &mut scratch::Scratch,
                account: &mut account::Account<'_>,
            ) -> bool {
                let index = board.index();
                scratch.repair.due.clear();
                for &(col, _) in board.trail_since(mark) {
                    let rows = board.rows_of(col);
                    account.charge(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                    for &(row, _) in rows {
                        if (scope == scope::Scope::All || !index.row_has_owned(row))
                            && board.shortfall(row) != 0
                        {
                            scratch.repair.due.insert(row);
                        }
                    }
                }
                let mut steps = 0_usize;
                while let Some(row) = scratch.repair.due.pop_first() {
                    if !account.check(limit) {
                        return false;
                    }
                    let shortfall = board.shortfall(row);
                    if shortfall == 0 {
                        continue;
                    }
                    steps = steps.saturating_add(1);
                    if steps > Aux::MAX_STEPS {
                        return false;
                    }
                    let Some((col, target)) =
                        self.find_shift(board, row, shortfall, scope, account)
                    else {
                        return false;
                    };
                    if !board.set_col(col, target) {
                        return false;
                    }
                    let rows = board.rows_of(col);
                    account.charge(u64::try_from(rows.len()).unwrap_or(u64::MAX));
                    for &(other, _) in rows {
                        if (scope == scope::Scope::All || !index.row_has_owned(other))
                            && board.shortfall(other) != 0
                        {
                            scratch.repair.due.insert(other);
                        }
                    }
                }

                true
            }

            fn find_shift(
                &self,
                board: &board::Board<'_>,
                row: usize,
                shortfall: i128,
                scope: scope::Scope,
                account: &mut account::Account<'_>,
            ) -> Option<(usize, i128)> {
                let index = board.index();
                let mut scanned = 0_u64;
                for &(col_id, coeff) in board.terms(row) {
                    scanned = scanned.saturating_add(1);
                    let slot = col_id.slot();
                    match index.col_kind(slot) {
                        kind::Kind::AuxBinary => {
                            let cur = board.value(slot);
                            let want_up =
                                (shortfall > 0 && coeff > 0) || (shortfall < 0 && coeff < 0);
                            let target = match (want_up, cur) {
                                (true, 0) => 1_i128,
                                (false, 1) => 0_i128,
                                _ => continue,
                            };
                            if board.allowed(slot, target)
                                && self.shift_safe(
                                    board,
                                    row,
                                    slot,
                                    target.saturating_sub(cur),
                                    scope,
                                    account,
                                )
                            {
                                account.charge(scanned);
                                return Some((slot, target));
                            }
                        }
                        kind::Kind::AuxTotal
                            if scope == scope::Scope::All && (coeff == 1 || coeff == -1) =>
                        {
                            let delta = match coeff {
                                1 => shortfall,
                                _ => {
                                    let Some(neg) = shortfall.checked_neg() else {
                                        account.charge(scanned);
                                        return None;
                                    };
                                    neg
                                }
                            };
                            let Some(target) = board.value(slot).checked_add(delta) else {
                                account.charge(scanned);
                                return None;
                            };
                            let (lo, hi) = board.range(slot);
                            if target >= lo
                                && target <= hi
                                && board.allowed(slot, target)
                                && self.shift_safe(board, row, slot, delta, scope, account)
                            {
                                account.charge(scanned);
                                return Some((slot, target));
                            }
                        }
                        _ => {}
                    }
                }
                account.charge(scanned);

                None
            }

            fn shift_safe(
                &self,
                board: &board::Board<'_>,
                row: usize,
                slot: usize,
                delta: i128,
                scope: scope::Scope,
                account: &mut account::Account<'_>,
            ) -> bool {
                let index = board.index();
                let mut scanned = 0_u64;
                for &(other, a) in board.rows_of(slot) {
                    scanned = scanned.saturating_add(1);
                    if other == row
                        || (scope == scope::Scope::NonOwned && index.row_has_owned(other))
                    {
                        continue;
                    }
                    let after = board
                        .activity(other)
                        .saturating_add(i128::from(a).saturating_mul(delta));
                    if place::Place::short(after, board.side(other)) != 0 {
                        account.charge(scanned);
                        return false;
                    }
                }
                account.charge(scanned);

                true
            }
        }
    }
}

use milp_core::control::{job, net, work};
use milp_core::model::{level, problem};
use milp_core::space::{hold, point};

use crate::heur::draw;
use crate::heur::post::board::scratch;
use crate::heur::post::objective::rank;

/// Generic dominance-safe post-schedule LNS over a problem's open lexicographic suffix.
///
/// Every candidate retained satisfies all linear rows, variable bounds, indicator records, lazy
/// families, proven prefix holds, and universal dominance (`Rule::dominates`) under `order`. Phase
/// caps are fixed constants independent of `budget`, which is read only as a stop threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Post {
    weights: work::Weights,
    order: level::Order,
}

/// Problem inputs for one [`Post::run`] invocation.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    /// Problem to polish.
    pub problem: &'a problem::MipProblem,
    /// Feasible incumbent starting point.
    pub start: &'a point::Point,
    /// Proven prefix-level holds that every candidate must continue to satisfy.
    pub proven_holds: &'a [hold::Hold],
    /// Open lexicographic suffix levels and their comparison rules.
    pub open_rules: &'a [(level::Id, level::Rule)],
}

/// Work budget, safety net, cancellation pace, and work meter for one [`Post::run`] invocation.
pub struct Limits<'a> {
    /// Maximum work units permitted for the polish run.
    pub budget: work::Units,
    /// Safety net checked for external abort signals.
    pub net: net::SafetyNet,
    /// Cooperative cancellation pace metered as entries are read.
    pub pace: &'a mut job::Pace,
    /// Work meter accumulating all polish and lazy-family work.
    pub meter: &'a mut work::Meter,
}

pub(crate) struct Context<'a, 'i, 'p> {
    pub(crate) rank: &'a mut rank::Rank,
    pub(crate) best_safe: &'a mut board::Board<'i>,
    pub(crate) scratch: &'a mut scratch::Scratch,
    pub(crate) account: &'a mut account::Account<'p>,
}

impl Post {
    const KICK_POLISH_UNITS: u64 = 16_384;
    const CONSOLIDATE_EVERY_KICKS: u32 = 4;
    const CONSOLIDATE_SLICE_UNITS: u64 = 16_384;
    const MAX_KICKS: u32 = 120;
    const SEED: u64 = 0x51A9_2026_1128;

    /// Creates a post-schedule LNS polisher priced by `weights` under lexicographic `order`.
    pub fn new(weights: work::Weights, order: level::Order) -> Post {
        Post { weights, order }
    }

    /// Returns the lexicographic level ordering used for dominance comparisons.
    pub fn order(&self) -> level::Order {
        self.order
    }

    /// Runs post-schedule LNS over `request` within `limits`, returning an improved universally
    /// dominating point if one is found.
    pub fn run(&self, request: Request<'_>, limits: Limits<'_>) -> Option<point::Point> {
        let budget = limits.budget;
        if budget.get() == 0 || request.open_rules.is_empty() || limits.net.fired() {
            return None;
        }
        let mut account =
            account::Account::new(self.weights, budget, limits.net, limits.pace, limits.meter);
        let index = index::Index::new(request.problem, request.proven_holds, request.open_rules)?;
        account.charge(index.setup_entries());
        if !account.check(budget) {
            return None;
        }
        let mut cur = board::Board::new(&index, request.start, budget, &mut account)?;
        let mut scratch = scratch::Scratch::new(
            index.layout().width(),
            index.layout().height(),
            index.max_owned_len(),
            index.objective().hold_len(),
            index.objective().open_rules().len(),
        );
        let mut rank = rank::Rank::new(
            self.order,
            index.objective().open_rules().to_vec(),
            cur.open_vals(),
        );
        let mut best_safe = cur.clone_metered(&mut account);
        let moves = move_set::MoveSet;
        let kicks = kick::Kick;
        let mut rng = draw::Draw::seeded(&[Post::SEED]);
        let has_loosened = index.objective().loosened() == loosened::Loosened::Loosened;

        let mut ctx = Context {
            rank: &mut rank,
            best_safe: &mut best_safe,
            scratch: &mut scratch,
            account: &mut account,
        };

        // 1. Initial local descent (budget-oblivious, stops only at budget/net/pace).
        moves.sweep(&mut cur, mode::Mode::Descent, budget, &mut ctx);

        let mut best_walk = cur.clone_metered(ctx.account);

        // 2. Initial hold-aware consolidation when any open prefix level is loosened.
        if has_loosened && ctx.account.check(budget) {
            let cap = work::Units::new(
                ctx.account
                    .spent()
                    .get()
                    .saturating_add(Post::CONSOLIDATE_SLICE_UNITS),
            )
            .min(budget);
            Post::consolidate(&moves, &best_walk, cap, &mut ctx);
        }

        // 3. Budget-oblivious destroy-and-repair kicks with periodic consolidation.
        for iter in 1..=Post::MAX_KICKS {
            if !ctx.account.check(budget) {
                break;
            }
            let Some(mut trial) = kicks.run(&best_walk, iter, &mut rng, budget, &mut ctx) else {
                continue;
            };
            if ctx.account.check(budget) {
                let polish_cap = work::Units::new(
                    ctx.account
                        .spent()
                        .get()
                        .saturating_add(Post::KICK_POLISH_UNITS),
                )
                .min(budget);
                moves.sweep(&mut trial, mode::Mode::Descent, polish_cap, &mut ctx);
            }
            if trial.open_vals() < best_walk.open_vals() {
                best_walk = trial;
            }
            if has_loosened
                && iter % Post::CONSOLIDATE_EVERY_KICKS == 0
                && ctx.account.check(budget)
            {
                let cap = work::Units::new(
                    ctx.account
                        .spent()
                        .get()
                        .saturating_add(Post::CONSOLIDATE_SLICE_UNITS),
                )
                .min(budget);
                Post::consolidate(&moves, &best_walk, cap, &mut ctx);
            }
        }

        ctx.account.flush();
        if !ctx.rank.dominates_base(ctx.best_safe.open_vals()) {
            return None;
        }

        ctx.best_safe.point()
    }

    fn consolidate<'i>(
        moves: &move_set::MoveSet,
        best_walk: &board::Board<'i>,
        cap: work::Units,
        ctx: &mut Context<'_, 'i, '_>,
    ) {
        let mut starts = vec![ctx.best_safe.clone_metered(ctx.account)];
        if best_walk.open_vals() != ctx.best_safe.open_vals() {
            starts.push(best_walk.clone_metered(ctx.account));
        }
        for mut start in starts {
            if !ctx.account.check(cap) || ctx.account.stopped() {
                break;
            }
            moves.sweep(&mut start, mode::Mode::Consolidate, cap, ctx);
        }
    }
}

mod account {
    use milp_core::control::{job, net, tally, work};

    use crate::heur::post::stop;

    // Tracks entries read, lazy-family charges, safety net and pace across the post-schedule loop,
    // decomposed by lifecycle into immutable limits, external handles, and mutable counters.
    pub(crate) struct Account<'a> {
        spec: AccountSpec,
        handles: AccountHandles<'a>,
        counters: AccountCounters,
    }

    struct AccountSpec {
        weights: work::Weights,
        budget: work::Units,
        net: net::SafetyNet,
    }

    struct AccountHandles<'a> {
        pace: &'a mut job::Pace,
        meter: &'a mut work::Meter,
    }

    struct AccountCounters {
        entries: u64,
        metered_entries: u64,
        charged_polish: work::Units,
        stop: stop::Stop,
    }

    impl<'a> Account<'a> {
        pub(crate) fn new(
            weights: work::Weights,
            budget: work::Units,
            net: net::SafetyNet,
            pace: &'a mut job::Pace,
            meter: &'a mut work::Meter,
        ) -> Account<'a> {
            Account {
                spec: AccountSpec {
                    weights,
                    budget,
                    net,
                },
                handles: AccountHandles { pace, meter },
                counters: AccountCounters {
                    entries: 0,
                    metered_entries: 0,
                    charged_polish: work::Units::new(0),
                    stop: stop::Stop::Running,
                },
            }
        }

        pub(crate) fn charge(&mut self, entries: u64) {
            self.counters.entries = self.counters.entries.saturating_add(entries);
        }

        pub(crate) fn charge_family(&mut self, family_meter: &work::Meter, checks: u64) {
            let call = tally::Tally::lazy(tally::Lazy { checks, entries: 0 });
            let combined = family_meter.tally().add(call);
            self.handles.meter.charge(family_meter.spent(), combined);
            self.handles.pace.meter(combined);
        }

        pub(crate) fn flush(&mut self) {
            let delta = self
                .counters
                .entries
                .saturating_sub(self.counters.metered_entries);
            if delta == 0 {
                return;
            }
            let target = self.spec.weights.polish(self.counters.entries);
            let units = target.less(self.counters.charged_polish);
            self.counters.charged_polish = target;
            self.counters.metered_entries = self.counters.entries;
            let tally = tally::Tally::polished(delta);
            self.handles.meter.charge(units, tally);
            if self.handles.pace.step(tally, delta) != job::Verdict::Go {
                self.counters.stop = stop::Stop::Stopped;
            }
        }

        pub(crate) fn spent(&mut self) -> work::Units {
            self.flush();

            self.handles.meter.spent()
        }

        pub(crate) fn check(&mut self, limit: work::Units) -> bool {
            self.flush();
            if self.counters.stop == stop::Stop::Stopped {
                return false;
            }
            if self.handles.meter.spent() >= self.spec.budget || self.spec.net.fired() {
                self.counters.stop = stop::Stop::Stopped;
                return false;
            }
            if self.handles.pace.did() != job::Verdict::Go {
                self.counters.stop = stop::Stop::Stopped;
                return false;
            }

            self.handles.meter.spent() < limit
        }

        pub(crate) fn stopped(&self) -> bool {
            self.counters.stop == stop::Stop::Stopped
        }
    }
}

mod ban {
    // Whether a repair candidate belongs to a group banned by the current destroy step.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) enum Ban {
        Allowed,
        Banned,
    }
}

mod loosened {
    // Whether any open prefix level permits slack around its best value, enabling consolidation.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Loosened {
        Exact,
        Loosened,
    }
}

mod mode {
    // How local descent judges candidate improvements over the open levels.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Mode {
        Descent,
        Consolidate,
    }
}

mod reach {
    // Which alternative groups a close-group move may route covered rows into.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Reach {
        ActiveOnly,
        AllowInactive,
    }
}

mod scope {
    // Which rows auxiliary repair inspects.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Scope {
        NonOwned,
        All,
    }
}

mod shared {
    // Whether at least two lazy families share an owned column, requiring cross-family verification.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Shared {
        Disjoint,
        Overlapping,
    }
}

mod stop {
    // Whether the post-schedule loop may continue or has reached a stop condition.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Stop {
        Running,
        Stopped,
    }
}

mod strategy {
    // Cyclic destroy-and-repair strategy chosen deterministically from the kick iteration count.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Strategy {
        CostSmall,
        CostLarge,
        RandomGroup,
        CoverSubset,
    }

    impl Strategy {
        pub(crate) fn of(iter: u32) -> Strategy {
            match iter % 4 {
                0 => Strategy::CostSmall,
                1 => Strategy::CostLarge,
                2 => Strategy::RandomGroup,
                _ => Strategy::CoverSubset,
            }
        }
    }
}

mod tier {
    // Priority tier for routing an exposed cover row into an active versus inactive group.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(crate) enum Tier {
        Active,
        Inactive,
    }
}

#[cfg(test)]
mod tests {
    mod behavior {
        pub(super) mod cascade {
            use milp_core::control::{tally, work};
            use milp_core::model::{column, row};
            use milp_core::space::{lazy, point};

            // Cascading family whose owned column equals `2 * support[0]`.
            pub(crate) struct CascadeFamily {
                fam_id: lazy::Id,
                support: [column::Id; 1],
                owned: [column::Id; 1],
            }

            impl CascadeFamily {
                pub(crate) fn new(
                    fam_id: lazy::Id,
                    src: column::Id,
                    dst: column::Id,
                ) -> CascadeFamily {
                    CascadeFamily {
                        fam_id,
                        support: [src],
                        owned: [dst],
                    }
                }
            }

            impl lazy::LazyFamily for CascadeFamily {
                fn id(&self) -> lazy::Id {
                    self.fam_id
                }

                fn capabilities(&self) -> lazy::Capabilities {
                    lazy::Capabilities::IntegralOnly
                }

                fn support(&self) -> &[column::Id] {
                    &self.support
                }

                fn owned(&self) -> &[column::Id] {
                    &self.owned
                }

                fn check(&self, pt: &point::Point, m: &mut work::Meter) -> lazy::Verdict {
                    m.charge(
                        work::Units::new(2),
                        tally::Tally::lazy(milp_core::control::tally::Lazy {
                            checks: 0,
                            entries: 1,
                        }),
                    );
                    let src = self.support.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                    let dst = self.owned.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                    if dst == src.saturating_mul(2) {
                        lazy::Verdict::Holds
                    } else {
                        lazy::Verdict::Violated { rows: Vec::new() }
                    }
                }

                fn complete(&self, pt: &point::Point, m: &mut work::Meter) -> Option<point::Point> {
                    m.charge(
                        work::Units::new(2),
                        tally::Tally::lazy(milp_core::control::tally::Lazy {
                            checks: 0,
                            entries: 1,
                        }),
                    );
                    let src = pt.value(*self.support.first()?)?;
                    let mut vals = pt.values().to_vec();
                    *vals.get_mut(self.owned.first()?.slot())? = src.checked_mul(2)?;

                    Some(point::Point::new(vals))
                }

                fn evaluate_owned(
                    &self,
                    values: &[i64],
                    out: &mut [i64],
                    m: &mut work::Meter,
                ) -> lazy::Evaluated {
                    m.charge(
                        work::Units::new(2),
                        tally::Tally::lazy(milp_core::control::tally::Lazy {
                            checks: 0,
                            entries: 1,
                        }),
                    );
                    let Some(&src) = self.support.first().and_then(|c| values.get(c.slot())) else {
                        return lazy::Evaluated::Mismatch;
                    };
                    let Some(dst) = out.first_mut() else {
                        return lazy::Evaluated::Mismatch;
                    };
                    let Some(doubled) = src.checked_mul(2) else {
                        return lazy::Evaluated::Refused;
                    };
                    *dst = doubled;

                    lazy::Evaluated::Counted
                }

                fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {
                }

                fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                    None
                }
            }
        }

        mod consolidate {
            use milp_core::control::{job, net, work};
            use milp_core::model::column as core_column;
            use milp_core::model::row as core_row;
            use milp_core::model::{builder, level};
            use milp_core::space::point;
            use milp_simplex::{column, row};

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            #[test]
            fn consolidates_open_groups_within_tolerance_hold() {
                let mut b = builder::Builder::new();
                let bin = column::Bounds::new(0, 1).unwrap();
                let x00 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x11 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x20 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x21 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x30 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x31 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let u0 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let u1 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let u2 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let u3 = b.column(bin, core_column::Integrality::Integer).unwrap();

                b.row(
                    vec![(x00, 1), (x20, 1), (x30, 1)],
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
                b.row(
                    vec![(x11, 1), (x21, 1), (x31, 1)],
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(1)),
                )
                .unwrap();
                b.row(
                    vec![(x00, 1), (u0, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(2)),
                )
                .unwrap();
                b.row(
                    vec![(x11, 1), (u1, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(3)),
                )
                .unwrap();
                b.row(
                    vec![(x20, 1), (u2, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(4)),
                )
                .unwrap();
                b.row(
                    vec![(x21, 1), (u2, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(5)),
                )
                .unwrap();
                b.row(
                    vec![(x30, 1), (u3, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(6)),
                )
                .unwrap();
                b.row(
                    vec![(x31, 1), (u3, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(7)),
                )
                .unwrap();

                let o0 = b
                    .objective(vec![
                        (x00, 100),
                        (x11, 105),
                        (x20, 105),
                        (x21, 105),
                        (x30, 200),
                        (x31, 200),
                    ])
                    .unwrap();
                let o1 = b
                    .objective(vec![(u0, 1), (u1, 1), (u2, 1), (u3, 1)])
                    .unwrap();
                let tol = level::Rule::Tolerance {
                    numerator: 5,
                    denominator: 100,
                };
                b.level(level::Level::new(
                    o0,
                    0,
                    Some(1),
                    tol,
                    None,
                    level::Position::Earlier,
                ))
                .unwrap();
                b.level(level::Level::new(
                    o1,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

                let problem = b.build();
                let start = point::Point::new(vec![1, 0, 0, 0, 0, 1, 1, 0, 0, 1]);
                fixture::check_all_feasible(&problem, &start);
                assert_eq!(fixture::eval_levels(&problem, &start), vec![300, 2]);

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let improved =
                    post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                        .run(
                            post::Request {
                                problem: &problem,
                                start: &start,
                                proven_holds: &[],
                                open_rules: &[
                                    (level::Id::new(0), tol),
                                    (level::Id::new(1), level::Rule::Exact),
                                ],
                            },
                            post::Limits {
                                budget: work::Units::new(50_000),
                                net: net::SafetyNet::Off,
                                pace: &mut pace,
                                meter: &mut m,
                            },
                        )
                        .expect("should consolidate to single group g2 within 5% tolerance");

                fixture::check_all_feasible(&problem, &improved);
                assert_eq!(fixture::eval_levels(&problem, &improved), vec![210, 1]);
            }
        }

        mod coupled {
            use std::sync::Arc;

            use milp_core::control::{job, net, work};
            use milp_core::model::column as core_column;
            use milp_core::model::row as core_row;
            use milp_core::model::{builder, level};
            use milp_core::space::{lazy, point};
            use milp_core::testing::charge;
            use milp_simplex::{column, row};

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            #[test]
            fn coupled_unary_and_auxiliary_indicator_repair() {
                let mut b = builder::Builder::new();
                let qty = column::Bounds::new(0, 2).unwrap();
                let bin = column::Bounds::new(0, 1).unwrap();
                let chg = column::Bounds::new(0, 200).unwrap();

                let x0 = b.column(qty, core_column::Integrality::Integer).unwrap();
                let x1 = b.column(qty, core_column::Integrality::Integer).unwrap();
                let z1 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let z2 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let u1 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let s1 = b.column(chg, core_column::Integrality::Integer).unwrap();
                let q1 = b.column(bin, core_column::Integrality::Integer).unwrap();

                b.row(
                    vec![(x0, 1), (x1, 1)],
                    row::Range::AtLeast(2),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
                b.row(
                    vec![(z1, 1), (z2, 1), (x1, -1)],
                    row::Range::Equal(0),
                    core_row::Origin::Model(core_row::Tag::new(1)),
                )
                .unwrap();
                b.row(
                    vec![(z2, 1), (z1, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(2)),
                )
                .unwrap();
                b.row(
                    vec![(x1, 1), (u1, -2)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(3)),
                )
                .unwrap();
                b.row(
                    vec![(q1, 1), (z1, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(4)),
                )
                .unwrap();
                b.row(
                    vec![(q1, 1), (z2, -1)],
                    row::Range::AtMost(0),
                    core_row::Origin::Model(core_row::Tag::new(5)),
                )
                .unwrap();
                b.row(
                    vec![(s1, 1), (q1, 50), (u1, -50)],
                    row::Range::AtLeast(0),
                    core_row::Origin::Model(core_row::Tag::new(6)),
                )
                .unwrap();

                let o0 = b.objective(vec![(x0, 100), (x1, 40), (s1, 1)]).unwrap();
                b.level(level::Level::new(
                    o0,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

                let fam =
                    charge::Charge::new(lazy::Id::new(0), vec![z1, z2], s1, vec![0, 80, 80, 10])
                        .unwrap();
                let problem = b
                    .build()
                    .with_families(lazy::Families::new(vec![Arc::new(fam)]))
                    .unwrap();

                let start = point::Point::new(vec![2, 0, 0, 0, 0, 0, 0]);
                fixture::check_all_feasible(&problem, &start);

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let improved =
                    post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                        .run(
                            post::Request {
                                problem: &problem,
                                start: &start,
                                proven_holds: &[],
                                open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                            },
                            post::Limits {
                                budget: work::Units::new(50_000),
                                net: net::SafetyNet::Off,
                                pace: &mut pace,
                                meter: &mut m,
                            },
                        )
                        .expect(
                            "should repair unary binaries and auxiliary indicator to reach cost 90",
                        );

                fixture::check_all_feasible(&problem, &improved);
                assert_eq!(improved.values(), &[0, 2, 1, 1, 1, 10, 1]);
                assert_eq!(fixture::eval_levels(&problem, &improved), vec![90]);
            }
        }

        mod descent {
            use milp_core::control::{job, net, work};
            use milp_core::model::{level, value};
            use milp_core::space::hold;

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            #[test]
            fn improves_unproved_incumbent_over_non_monotone_lazy_families() {
                let syn = fixture::build_synthetic(false, false, false);
                let start = fixture::point_with(
                    20,
                    &[
                        (0, 1),
                        (1, 1),
                        (8, 1),
                        (12, 1),
                        (14, 1),
                        (16, 120),
                        (18, 80),
                    ],
                );
                fixture::check_all_feasible(&syn.problem, &start);
                let base_vals = fixture::eval_levels(&syn.problem, &start);
                assert_eq!(base_vals, vec![0, 470, 2]);

                let holds = vec![hold::Hold::new(level::Id::new(0), value::Value::from(0))];
                let open_rules = vec![
                    (
                        level::Id::new(1),
                        level::Rule::Tolerance {
                            numerator: 5,
                            denominator: 100,
                        },
                    ),
                    (level::Id::new(2), level::Rule::Exact),
                ];

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let runner = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly);
                let improved = runner
                    .run(
                        post::Request {
                            problem: &syn.problem,
                            start: &start,
                            proven_holds: &holds,
                            open_rules: &open_rules,
                        },
                        post::Limits {
                            budget: work::Units::new(100_000),
                            net: net::SafetyNet::Off,
                            pace: &mut pace,
                            meter: &mut m,
                        },
                    )
                    .expect("should improve suboptimal start");

                fixture::check_all_feasible(&syn.problem, &improved);
                let new_vals = fixture::eval_levels(&syn.problem, &improved);
                assert_eq!(new_vals, vec![0, 190, 1]);
                assert!(m.spent().get() > 0);
                assert!(m.tally().polished_entries() > 0);
                assert!(m.tally().lazy_counts().checks > 0);
            }

            #[test]
            fn respects_veto_exclusion_and_cascading_overlapping_families() {
                let syn = fixture::build_synthetic(true, true, true);
                let start = fixture::point_with(
                    21,
                    &[
                        (0, 1),
                        (1, 1),
                        (8, 1),
                        (12, 1),
                        (14, 1),
                        (16, 120),
                        (18, 80),
                        (20, 160),
                    ],
                );
                fixture::check_all_feasible(&syn.problem, &start);

                let holds = vec![hold::Hold::new(level::Id::new(0), value::Value::from(0))];
                let open_rules = vec![
                    (
                        level::Id::new(1),
                        level::Rule::Tolerance {
                            numerator: 5,
                            denominator: 100,
                        },
                    ),
                    (level::Id::new(2), level::Rule::Exact),
                ];

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let improved =
                    post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                        .run(
                            post::Request {
                                problem: &syn.problem,
                                start: &start,
                                proven_holds: &holds,
                                open_rules: &open_rules,
                            },
                            post::Limits {
                                budget: work::Units::new(100_000),
                                net: net::SafetyNet::Off,
                                pace: &mut pace,
                                meter: &mut m,
                            },
                        )
                        .expect(
                            "should find valid improvement respecting veto, exclusion and cascade",
                        );

                fixture::check_all_feasible(&syn.problem, &improved);
                let new_vals = fixture::eval_levels(&syn.problem, &improved);
                assert_eq!(new_vals, vec![0, 255, 1]);
                assert_eq!(
                    improved.values().get(20).copied(),
                    improved.values().get(18).map(|v| v * 2)
                );
            }

            #[test]
            fn strictly_dominance_safe_under_tolerance_holds() {
                let syn = fixture::build_synthetic(false, false, false);
                let start = fixture::point_with(20, &[(3, 1), (4, 1), (5, 1), (13, 1), (17, 10)]);
                fixture::check_all_feasible(&syn.problem, &start);

                let holds = vec![hold::Hold::new(level::Id::new(0), value::Value::from(0))];
                let open_rules = vec![
                    (
                        level::Id::new(1),
                        level::Rule::Tolerance {
                            numerator: 5,
                            denominator: 100,
                        },
                    ),
                    (level::Id::new(2), level::Rule::Exact),
                ];

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let res = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                    .run(
                        post::Request {
                            problem: &syn.problem,
                            start: &start,
                            proven_holds: &holds,
                            open_rules: &open_rules,
                        },
                        post::Limits {
                            budget: work::Units::new(50_000),
                            net: net::SafetyNet::Off,
                            pace: &mut pace,
                            meter: &mut m,
                        },
                    );
                assert!(res.is_none(), "optimal start must not be replaced");
            }
        }

        mod limits {
            use std::sync::atomic::{AtomicU64, Ordering};

            use milp_core::control::{self, job, net, work};
            use milp_core::model::{level, value};
            use milp_core::space::hold;

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            #[test]
            fn respects_safety_net_and_pace_limit_without_overrun() {
                static NET_READS: AtomicU64 = AtomicU64::new(0);
                NET_READS.store(0, Ordering::Relaxed);

                let syn = fixture::build_synthetic(false, false, false);
                let start = fixture::point_with(20, &[(0, 1), (1, 1), (2, 1), (12, 1), (16, 120)]);
                let holds = vec![hold::Hold::new(level::Id::new(0), value::Value::from(0))];
                let open_rules = vec![
                    (level::Id::new(1), level::Rule::Exact),
                    (level::Id::new(2), level::Rule::Exact),
                ];
                let runner = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly);

                let countdown = net::Countdown::new(&NET_READS, 5);
                let mut pace = job::Pace::idle();
                let mut m_net = work::Meter::default();
                let out_net = runner.run(
                    post::Request {
                        problem: &syn.problem,
                        start: &start,
                        proven_holds: &holds,
                        open_rules: &open_rules,
                    },
                    post::Limits {
                        budget: work::Units::new(1_000_000),
                        net: net::SafetyNet::Checks(countdown),
                        pace: &mut pace,
                        meter: &mut m_net,
                    },
                );
                if let Some(pt) = out_net {
                    fixture::check_all_feasible(&syn.problem, &pt);
                }
                assert!(NET_READS.load(Ordering::Relaxed) >= 5);
                assert!(m_net.spent().get() < 50_000);

                let g = work::Units::new(128);
                let cap = work::Units::new(512);
                let job = job::Job::new(work::Limit::At(cap), None);
                let mut paced =
                    job::Pace::new(Some(&job), control::Point::Polish, work::Grain::new(g, g));
                let mut m_pace = work::Meter::default();
                let out_pace = runner.run(
                    post::Request {
                        problem: &syn.problem,
                        start: &start,
                        proven_holds: &holds,
                        open_rules: &open_rules,
                    },
                    post::Limits {
                        budget: work::Units::new(1_000_000),
                        net: net::SafetyNet::Off,
                        pace: &mut paced,
                        meter: &mut m_pace,
                    },
                );
                if let Some(pt) = out_pace {
                    fixture::check_all_feasible(&syn.problem, &pt);
                }
                assert!(
                    job.stopped().is_some(),
                    "paced run should stop at job limit"
                );
                let measured = job.measured_done().unwrap_or(work::Units::new(0)).get();
                assert!(
                    measured <= cap.get() + g.get(),
                    "measured {measured} exceeded cap {} + grain {}",
                    cap.get(),
                    g.get()
                );
            }
        }

        mod ordering {
            use std::sync::Arc;

            use milp_core::control::{job, net, tally, work};
            use milp_core::model::{builder, column, level, row};
            use milp_core::space::{lazy, point};
            use milp_core::testing::charge;
            use milp_simplex::{column as engine_column, row as engine_row};

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            // Refusal-only family that holds iff `(primary == 0 && owned == 50) || (primary == 1 && owned == 10)`.
            // Placed at a lower family index than the owning family to prove owning families update first.
            struct AgreeFamily {
                fam_id: lazy::Id,
                support: [column::Id; 2],
            }

            impl lazy::LazyFamily for AgreeFamily {
                fn id(&self) -> lazy::Id {
                    self.fam_id
                }

                fn capabilities(&self) -> lazy::Capabilities {
                    lazy::Capabilities::IntegralOnly
                }

                fn support(&self) -> &[column::Id] {
                    &self.support
                }

                fn owned(&self) -> &[column::Id] {
                    &[]
                }

                fn check(&self, pt: &point::Point, m: &mut work::Meter) -> lazy::Verdict {
                    m.charge(
                        work::Units::new(1),
                        tally::Tally::lazy(milp_core::control::tally::Lazy {
                            checks: 0,
                            entries: 2,
                        }),
                    );
                    let p = self.support.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                    let s = self.support.get(1).and_then(|c| pt.value(*c)).unwrap_or(0);
                    let ok = (p == 0 && s == 50) || (p == 1 && s == 10);
                    match ok {
                        true => lazy::Verdict::Holds,
                        false => lazy::Verdict::Violated { rows: Vec::new() },
                    }
                }

                fn complete(&self, pt: &point::Point, m: &mut work::Meter) -> Option<point::Point> {
                    match self.check(pt, m) {
                        lazy::Verdict::Holds => Some(pt.clone()),
                        lazy::Verdict::Violated { .. } => None,
                    }
                }

                fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {
                }

                fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                    None
                }
            }

            #[test]
            fn refusal_only_family_observes_higher_indexed_owning_family_update() {
                let mut b = builder::Builder::new();
                let bin = engine_column::Bounds::new(0, 1).unwrap();
                let chg = engine_column::Bounds::new(0, 100).unwrap();
                let x0 = b.column(bin, column::Integrality::Integer).unwrap();
                let x1 = b.column(bin, column::Integrality::Integer).unwrap();
                let s = b.column(chg, column::Integrality::Integer).unwrap();

                b.row(
                    vec![(x0, 1), (x1, 1)],
                    engine_row::Range::Equal(1),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
                let o0 = b.objective(vec![(x0, 50), (x1, 10), (s, 1)]).unwrap();
                b.level(level::Level::new(
                    o0,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

                // Family 0 (refusal-only) has lower id than Family 1 (owning); must see updated `s = 10`.
                let check_fam = AgreeFamily {
                    fam_id: lazy::Id::new(0),
                    support: [x1, s],
                };
                let own_fam =
                    charge::Charge::new(lazy::Id::new(1), vec![x0, x1], s, vec![0, 50, 10, 0])
                        .unwrap();
                let problem = b
                    .build()
                    .with_families(lazy::Families::new(vec![
                        Arc::new(check_fam),
                        Arc::new(own_fam),
                    ]))
                    .unwrap();

                let start = point::Point::new(vec![1, 0, 50]);
                fixture::check_all_feasible(&problem, &start);

                let mut pace = job::Pace::idle();
                let mut m = work::Meter::default();
                let improved =
                    post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                        .run(
                            post::Request {
                                problem: &problem,
                                start: &start,
                                proven_holds: &[],
                                open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                            },
                            post::Limits {
                                budget: work::Units::new(20_000),
                                net: net::SafetyNet::Off,
                                pace: &mut pace,
                                meter: &mut m,
                            },
                        )
                        .expect("owning family must update before refusal-only check");

                fixture::check_all_feasible(&problem, &improved);
                assert_eq!(improved.values(), &[0, 1, 10]);
                assert_eq!(fixture::eval_levels(&problem, &improved), vec![20]);
            }
        }

        mod prefix {
            use milp_core::control::{job, net, work};
            use milp_core::model::{level, value};
            use milp_core::space::hold;

            use crate::heur::post;
            use crate::heur::post::tests::fixture;

            #[test]
            fn strict_prefix_property_and_determinism_across_budgets() {
                let make_start =
                    || fixture::point_with(20, &[(0, 1), (1, 1), (2, 1), (12, 1), (16, 120)]);
                let holds = vec![hold::Hold::new(level::Id::new(0), value::Value::from(0))];
                let open_rules = vec![
                    (
                        level::Id::new(1),
                        level::Rule::Tolerance {
                            numerator: 5,
                            denominator: 100,
                        },
                    ),
                    (level::Id::new(2), level::Rule::Exact),
                ];
                let runner = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly);
                let budgets = [600_u64, 1_200, 2_400, 4_800, 20_000];

                let mut traces: Vec<Vec<(u32, Vec<i64>)>> = Vec::new();
                let mut objs: Vec<Vec<i128>> = Vec::new();

                for &b in &budgets {
                    let syn = fixture::build_synthetic(false, false, false);
                    let start = make_start();
                    let mut pace = job::Pace::idle();
                    let mut m = work::Meter::default();
                    let out = runner.run(
                        post::Request {
                            problem: &syn.problem,
                            start: &start,
                            proven_holds: &holds,
                            open_rules: &open_rules,
                        },
                        post::Limits {
                            budget: work::Units::new(b),
                            net: net::SafetyNet::Off,
                            pace: &mut pace,
                            meter: &mut m,
                        },
                    );
                    let chosen = out.as_ref().unwrap_or(&start);
                    fixture::check_all_feasible(&syn.problem, chosen);
                    objs.push(fixture::eval_levels(&syn.problem, chosen));
                    traces.push(syn.log.lock().unwrap().clone());
                }

                for pair in traces.windows(2) {
                    let [smaller, larger] = pair else {
                        continue;
                    };
                    assert!(
                        larger.starts_with(smaller),
                        "smaller trace len {} is not a prefix of larger trace len {}",
                        smaller.len(),
                        larger.len()
                    );
                }
                for pair in objs.windows(2) {
                    let [before, after] = pair else {
                        continue;
                    };
                    assert!(after <= before, "worsened: {before:?} -> {after:?}");
                }

                let syn_a = fixture::build_synthetic(false, false, false);
                let syn_b = fixture::build_synthetic(false, false, false);
                let start = make_start();
                let (mut pace_a, mut pace_b) = (job::Pace::idle(), job::Pace::idle());
                let (mut meter_a, mut meter_b) = (work::Meter::default(), work::Meter::default());
                let out_a = runner.run(
                    post::Request {
                        problem: &syn_a.problem,
                        start: &start,
                        proven_holds: &holds,
                        open_rules: &open_rules,
                    },
                    post::Limits {
                        budget: work::Units::new(2_400),
                        net: net::SafetyNet::Off,
                        pace: &mut pace_a,
                        meter: &mut meter_a,
                    },
                );
                let out_b = runner.run(
                    post::Request {
                        problem: &syn_b.problem,
                        start: &start,
                        proven_holds: &holds,
                        open_rules: &open_rules,
                    },
                    post::Limits {
                        budget: work::Units::new(2_400),
                        net: net::SafetyNet::Off,
                        pace: &mut pace_b,
                        meter: &mut meter_b,
                    },
                );
                assert_eq!(out_a, out_b);
                assert_eq!(meter_a, meter_b);
                assert_eq!(*syn_a.log.lock().unwrap(), *syn_b.log.lock().unwrap());
            }
        }

        pub(super) mod recording {
            use std::sync::{Arc, Mutex};

            use milp_core::control::work;
            use milp_core::model::{column, row};
            use milp_core::space::{lazy, point};
            use milp_core::testing::charge;

            // Wraps a `Charge` family and records every evaluation `(family_id, support_values)` so prefix
            // and determinism tests can assert exact call-sequence identity.
            pub(crate) struct RecordingCharge {
                inner: charge::Charge,
                log: Arc<Mutex<Vec<(u32, Vec<i64>)>>>,
            }

            impl RecordingCharge {
                pub(crate) fn new(
                    inner: charge::Charge,
                    log: Arc<Mutex<Vec<(u32, Vec<i64>)>>>,
                ) -> RecordingCharge {
                    RecordingCharge { inner, log }
                }
            }

            impl lazy::LazyFamily for RecordingCharge {
                fn id(&self) -> lazy::Id {
                    self.inner.id()
                }

                fn capabilities(&self) -> lazy::Capabilities {
                    self.inner.capabilities()
                }

                fn support(&self) -> &[column::Id] {
                    self.inner.support()
                }

                fn owned(&self) -> &[column::Id] {
                    self.inner.owned()
                }

                fn check(&self, pt: &point::Point, m: &mut work::Meter) -> lazy::Verdict {
                    self.inner.check(pt, m)
                }

                fn complete(&self, pt: &point::Point, m: &mut work::Meter) -> Option<point::Point> {
                    self.inner.complete(pt, m)
                }

                fn evaluate_owned(
                    &self,
                    values: &[i64],
                    out: &mut [i64],
                    m: &mut work::Meter,
                ) -> lazy::Evaluated {
                    let sup: Vec<i64> = self
                        .inner
                        .support()
                        .iter()
                        .filter_map(|c| values.get(c.slot()).copied())
                        .collect();
                    if let Ok(mut guard) = self.log.lock() {
                        guard.push((self.inner.id().get(), sup));
                    }
                    self.inner.evaluate_owned(values, out, m)
                }

                fn separate(
                    &self,
                    pt: &point::Relaxed,
                    out: &mut Vec<row::Row>,
                    m: &mut work::Meter,
                ) {
                    self.inner.separate(pt, out, m);
                }

                fn locks(&self, col: column::Id) -> Option<lazy::Locks> {
                    self.inner.locks(col)
                }
            }
        }
    }

    mod fixture {
        use std::sync::{Arc, Mutex};

        use milp_core::control::work;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, column, level, problem};
        use milp_core::space::{lazy, point};
        use milp_core::testing::{charge, veto};
        use milp_simplex::{column as engine_column, row};

        use crate::heur::post::tests::behavior::{cascade, recording};

        pub(super) struct Synthetic {
            pub(super) problem: problem::MipProblem,
            pub(super) log: Arc<Mutex<Vec<(u32, Vec<i64>)>>>,
        }

        pub(super) fn build_synthetic(
            with_veto: bool,
            with_cascade: bool,
            with_exclusion: bool,
        ) -> Synthetic {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).unwrap();
            let chg_box = engine_column::Bounds::new(0, 500).unwrap();
            let x: Vec<column::Id> = (0..12)
                .map(|_| b.column(bin, column::Integrality::Integer).unwrap())
                .collect();
            let used: Vec<column::Id> = (0..4)
                .map(|_| b.column(bin, column::Integrality::Integer).unwrap())
                .collect();
            let charge_cols: Vec<column::Id> = (0..4)
                .map(|_| b.column(chg_box, column::Integrality::Integer).unwrap())
                .collect();
            let extra = with_cascade.then(|| {
                b.column(
                    engine_column::Bounds::new(0, 1_000).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap()
            });

            let mut tag_id = 0_u32;
            for item in 0..3 {
                let terms: Vec<(column::Id, i64)> =
                    (0..4).map(|g| (*x.get(g * 3 + item).unwrap(), 1)).collect();
                b.row(
                    terms,
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(tag_id)),
                )
                .unwrap();
                tag_id += 1;
            }

            for g in 0..4 {
                let u = *used.get(g).unwrap();
                for item in 0..3 {
                    b.row(
                        vec![(*x.get(g * 3 + item).unwrap(), 1), (u, -1)],
                        row::Range::AtMost(0),
                        core_row::Origin::Model(core_row::Tag::new(tag_id)),
                    )
                    .unwrap();
                    tag_id += 1;
                }
            }

            if with_exclusion {
                b.row(
                    vec![(*x.get(3).unwrap(), 1), (*x.get(4).unwrap(), 1)],
                    row::Range::AtMost(1),
                    core_row::Origin::Model(core_row::Tag::new(tag_id)),
                )
                .unwrap();
            }

            let item_costs: [i64; 12] = [100, 100, 100, 60, 60, 60, 70, 70, 70, 50, 50, 50];

            let o0 = b.objective(vec![(*used.get(3).unwrap(), 1)]).unwrap();
            let mut l1_terms: Vec<(column::Id, i64)> = x
                .iter()
                .copied()
                .zip(item_costs)
                .chain(charge_cols.iter().copied().map(|c| (c, 1)))
                .collect();
            if let Some(ex) = extra {
                l1_terms.push((ex, 1));
            }
            let o1 = b.objective(l1_terms).unwrap();
            let o2 = b
                .objective(used.iter().copied().map(|u| (u, 1)).collect())
                .unwrap();

            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Tolerance {
                    numerator: 5,
                    denominator: 100,
                },
                None,
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o2,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

            let log = Arc::new(Mutex::new(Vec::new()));
            let tables: [[i64; 8]; 4] = [
                [0, 120, 120, 120, 120, 120, 120, 120],
                [0, 90, 90, 40, 90, 40, 40, 10],
                [0, 80, 80, 60, 80, 60, 60, 15],
                [0, 5, 5, 5, 5, 5, 5, 5],
            ];
            let mut fams: Vec<Arc<dyn lazy::LazyFamily + Send + Sync>> = Vec::new();
            for (g, table) in tables.iter().enumerate() {
                let sup = vec![
                    *x.get(g * 3).unwrap(),
                    *x.get(g * 3 + 1).unwrap(),
                    *x.get(g * 3 + 2).unwrap(),
                ];
                let chg = charge::Charge::new(
                    lazy::Id::new(u32::try_from(g).unwrap()),
                    sup,
                    *charge_cols.get(g).unwrap(),
                    table.to_vec(),
                )
                .unwrap();
                fams.push(Arc::new(recording::RecordingCharge::new(
                    chg,
                    Arc::clone(&log),
                )));
            }
            if with_veto {
                let v = veto::Veto::new(
                    lazy::Id::new(10),
                    vec![*x.get(3).unwrap(), *x.get(4).unwrap(), *x.get(5).unwrap()],
                    0b111,
                    veto::Reach::Exact,
                )
                .unwrap();
                fams.push(Arc::new(v));
            }
            if let Some(ex) = extra {
                fams.push(Arc::new(cascade::CascadeFamily::new(
                    lazy::Id::new(20),
                    *charge_cols.get(2).unwrap(),
                    ex,
                )));
            }

            let problem = b.build().with_families(lazy::Families::new(fams)).unwrap();

            Synthetic { problem, log }
        }

        pub(super) fn point_with(len: usize, entries: &[(usize, i64)]) -> point::Point {
            let mut vals = vec![0_i64; len];
            for &(slot, val) in entries {
                if let Some(entry) = vals.get_mut(slot) {
                    *entry = val;
                }
            }

            point::Point::new(vals)
        }

        pub(super) fn eval_levels(problem: &problem::MipProblem, pt: &point::Point) -> Vec<i128> {
            problem
                .objectives()
                .levels()
                .map(|(_, lvl)| {
                    let obj = problem.objectives().objective(lvl.objective()).unwrap();
                    obj.terms().iter().fold(lvl.offset(), |sum, &(col, coeff)| {
                        sum + i128::from(coeff) * i128::from(pt.value(col).unwrap())
                    })
                })
                .collect()
        }

        pub(super) fn check_all_feasible(problem: &problem::MipProblem, pt: &point::Point) {
            assert_eq!(pt.values().len(), problem.columns().len());
            for (id, col) in problem.columns().iter() {
                let v = pt.value(id).unwrap();
                assert!(
                    v >= col.bounds().lower() && v <= col.bounds().upper(),
                    "col {id:?} value {v} outside {:?}",
                    col.bounds()
                );
            }
            for (rid, r) in problem.rows().iter() {
                let act: i128 = r
                    .terms()
                    .iter()
                    .map(|&(c, a)| i128::from(a) * i128::from(pt.value(c).unwrap()))
                    .sum();
                let ok = match r.range() {
                    row::Range::AtMost(u) => act <= i128::from(u),
                    row::Range::AtLeast(l) => act >= i128::from(l),
                    row::Range::Between(bt) => {
                        act >= i128::from(bt.lower()) && act <= i128::from(bt.upper())
                    }
                    row::Range::Equal(e) => act == i128::from(e),
                };
                assert!(ok, "row {rid:?} activity {act} violates {:?}", r.range());
            }
            let mut m = work::Meter::default();
            for fam in problem.families().iter() {
                assert_eq!(
                    fam.check(pt, &mut m),
                    lazy::Verdict::Holds,
                    "family {:?} violated at {:?}",
                    fam.id(),
                    pt.values()
                );
            }
        }
    }

    mod refused {
        use std::sync::Arc;

        use milp_core::control::{job, net, tally, work};
        use milp_core::model::{builder, column, level, row};
        use milp_core::space::{lazy, point};
        use milp_simplex::{column as engine_column, row as engine_row};

        use crate::heur::post;
        use crate::heur::post::tests::fixture;

        struct RefusingFamily {
            fam_id: lazy::Id,
            support: Vec<column::Id>,
            owned: [column::Id; 1],
        }

        impl lazy::LazyFamily for RefusingFamily {
            fn id(&self) -> lazy::Id {
                self.fam_id
            }

            fn capabilities(&self) -> lazy::Capabilities {
                lazy::Capabilities::IntegralOnly
            }

            fn support(&self) -> &[column::Id] {
                &self.support
            }

            fn owned(&self) -> &[column::Id] {
                &self.owned
            }

            fn check(&self, pt: &point::Point, m: &mut work::Meter) -> lazy::Verdict {
                m.charge(
                    work::Units::new(2),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 2,
                    }),
                );
                let s0 = self.support.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                if s0 == 1 {
                    return lazy::Verdict::Violated { rows: Vec::new() };
                }
                let s1 = self.support.get(1).and_then(|c| pt.value(*c)).unwrap_or(0);
                let want = if s1 == 1 { 25 } else { 100 };
                let cur = self.owned.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                if cur >= want {
                    lazy::Verdict::Holds
                } else {
                    lazy::Verdict::Violated { rows: Vec::new() }
                }
            }

            fn complete(&self, pt: &point::Point, m: &mut work::Meter) -> Option<point::Point> {
                m.charge(
                    work::Units::new(2),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 2,
                    }),
                );
                if pt.value(*self.support.first()?)? == 1 {
                    return None;
                }
                let want = if pt.value(*self.support.get(1)?)? == 1 {
                    25
                } else {
                    100
                };
                let mut vals = pt.values().to_vec();
                *vals.get_mut(self.owned.first()?.slot())? = want;
                Some(point::Point::new(vals))
            }

            fn evaluate_owned(
                &self,
                values: &[i64],
                out: &mut [i64],
                m: &mut work::Meter,
            ) -> lazy::Evaluated {
                m.charge(
                    work::Units::new(2),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 2,
                    }),
                );
                let s0 = self
                    .support
                    .first()
                    .and_then(|c| values.get(c.slot()).copied())
                    .unwrap_or(0);
                if s0 == 1 {
                    return lazy::Evaluated::Refused;
                }
                let s1 = self
                    .support
                    .get(1)
                    .and_then(|c| values.get(c.slot()).copied())
                    .unwrap_or(0);
                let Some(dst) = out.first_mut() else {
                    return lazy::Evaluated::Mismatch;
                };
                *dst = if s1 == 1 { 25 } else { 100 };
                lazy::Evaluated::Counted
            }

            fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

            fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                None
            }
        }

        #[test]
        fn rejects_refused_lazy_evaluation_and_finds_best_valid_point() {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).unwrap();
            let chg = engine_column::Bounds::new(0, 200).unwrap();
            let x0 = b.column(bin, column::Integrality::Integer).unwrap();
            let x1 = b.column(bin, column::Integrality::Integer).unwrap();
            let x2 = b.column(bin, column::Integrality::Integer).unwrap();
            let s = b.column(chg, column::Integrality::Integer).unwrap();

            b.row(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            let o0 = b
                .objective(vec![(x0, 1), (x1, 10), (x2, 50), (s, 1)])
                .unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

            let fam = RefusingFamily {
                fam_id: lazy::Id::new(0),
                support: vec![x0, x1],
                owned: [s],
            };
            let problem = b
                .build()
                .with_families(lazy::Families::new(vec![Arc::new(fam)]))
                .unwrap();

            let start = point::Point::new(vec![0, 0, 1, 100]);
            fixture::check_all_feasible(&problem, &start);

            let mut pace = job::Pace::idle();
            let mut m = work::Meter::default();
            let improved = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly)
                .run(
                    post::Request {
                        problem: &problem,
                        start: &start,
                        proven_holds: &[],
                        open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                    },
                    post::Limits {
                        budget: work::Units::new(50_000),
                        net: net::SafetyNet::Off,
                        pace: &mut pace,
                        meter: &mut m,
                    },
                )
                .expect("should move from x2 to x1 while rejecting refused x0");

            fixture::check_all_feasible(&problem, &improved);
            assert_eq!(improved.values(), &[0, 1, 0, 25]);
            assert_eq!(fixture::eval_levels(&problem, &improved), vec![35]);
        }
    }

    mod soundness {
        use std::sync::Arc;

        use milp_core::control::{job, net, tally, work};
        use milp_core::model::{builder, column, level, row};
        use milp_core::space::{lazy, point};
        use milp_core::testing::veto;
        use milp_simplex::{column as engine_column, row as engine_row};

        use crate::heur::post;
        use crate::heur::post::tests::fixture;

        // Family that pins an owned binary column `s` to `1` regardless of `driver`, simulating an owned
        // column that also appears as the negative binary in a VUB row `x - s <= 0`.
        struct ConstantOwned {
            fam_id: lazy::Id,
            support: [column::Id; 1],
            owned: [column::Id; 1],
        }

        impl lazy::LazyFamily for ConstantOwned {
            fn id(&self) -> lazy::Id {
                self.fam_id
            }

            fn capabilities(&self) -> lazy::Capabilities {
                lazy::Capabilities::IntegralOnly
            }

            fn support(&self) -> &[column::Id] {
                &self.support
            }

            fn owned(&self) -> &[column::Id] {
                &self.owned
            }

            fn check(&self, pt: &point::Point, m: &mut work::Meter) -> lazy::Verdict {
                m.charge(
                    work::Units::new(1),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 1,
                    }),
                );
                let val = self.owned.first().and_then(|c| pt.value(*c)).unwrap_or(0);
                match val == 1 {
                    true => lazy::Verdict::Holds,
                    false => lazy::Verdict::Violated { rows: Vec::new() },
                }
            }

            fn complete(&self, pt: &point::Point, m: &mut work::Meter) -> Option<point::Point> {
                m.charge(
                    work::Units::new(1),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 1,
                    }),
                );
                let mut vals = pt.values().to_vec();
                *vals.get_mut(self.owned.first()?.slot())? = 1;
                Some(point::Point::new(vals))
            }

            fn evaluate_owned(
                &self,
                _values: &[i64],
                out: &mut [i64],
                m: &mut work::Meter,
            ) -> lazy::Evaluated {
                m.charge(
                    work::Units::new(1),
                    tally::Tally::lazy(milp_core::control::tally::Lazy {
                        checks: 0,
                        entries: 1,
                    }),
                );
                let Some(dst) = out.first_mut() else {
                    return lazy::Evaluated::Mismatch;
                };
                *dst = 1;
                lazy::Evaluated::Counted
            }

            fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

            fn locks(&self, _: column::Id) -> Option<lazy::Locks> {
                None
            }
        }

        #[test]
        fn owned_binary_gating_column_is_never_corrupted_as_opener() {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).unwrap();
            let x0 = b.column(bin, column::Integrality::Integer).unwrap();
            let x1 = b.column(bin, column::Integrality::Integer).unwrap();
            let driver = b.column(bin, column::Integrality::Integer).unwrap();
            let s = b.column(bin, column::Integrality::Integer).unwrap();

            b.row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            // VUB row where lazy-family-owned binary `s` gates `x0`; `s` must never be treated as an opener.
            b.row(
                vec![(x0, 1), (s, -1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
            let o0 = b.objective(vec![(x0, 10), (x1, 15), (s, 100)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

            let fam = ConstantOwned {
                fam_id: lazy::Id::new(0),
                support: [driver],
                owned: [s],
            };
            let problem = b
                .build()
                .with_families(lazy::Families::new(vec![Arc::new(fam)]))
                .unwrap();

            let start = point::Point::new(vec![1, 0, 0, 1]);
            fixture::check_all_feasible(&problem, &start);

            let mut pace = job::Pace::idle();
            let mut m = work::Meter::default();
            let out = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly).run(
                post::Request {
                    problem: &problem,
                    start: &start,
                    proven_holds: &[],
                    open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                },
                post::Limits {
                    budget: work::Units::new(20_000),
                    net: net::SafetyNet::Off,
                    pace: &mut pace,
                    meter: &mut m,
                },
            );
            // Moving x0 -> x1 must NOT drop owned binary `s` to 0; start is already optimal at 110.
            assert!(out.is_none(), "owned binary must not be dropped to 0");
        }

        #[test]
        fn rejects_start_violating_untouched_lazy_family() {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).unwrap();
            let x0 = b.column(bin, column::Integrality::Integer).unwrap();
            let x1 = b.column(bin, column::Integrality::Integer).unwrap();
            let u = b.column(bin, column::Integrality::Integer).unwrap();

            b.row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            let o0 = b.objective(vec![(x0, 100), (x1, 10)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

            let fam = veto::Veto::new(lazy::Id::new(0), vec![u], 0b1, veto::Reach::Exact).unwrap();
            let problem = b
                .build()
                .with_families(lazy::Families::new(vec![Arc::new(fam)]))
                .unwrap();

            // `u = 1` violates the untouched veto family, even though `x0 -> x1` would lower cost.
            let bad_start = point::Point::new(vec![1, 0, 1]);
            let mut pace = job::Pace::idle();
            let mut m = work::Meter::default();
            let out = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly).run(
                post::Request {
                    problem: &problem,
                    start: &bad_start,
                    proven_holds: &[],
                    open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                },
                post::Limits {
                    budget: work::Units::new(20_000),
                    net: net::SafetyNet::Off,
                    pace: &mut pace,
                    meter: &mut m,
                },
            );
            assert!(out.is_none());
            assert!(m.tally().lazy_counts().checks > 0);
        }

        #[test]
        fn failed_kicks_flush_touched_entries_into_meter() {
            let mut b = builder::Builder::new();
            let bin = engine_column::Bounds::new(0, 1).unwrap();
            let x0 = b.column(bin, column::Integrality::Integer).unwrap();
            let x1 = b.column(bin, column::Integrality::Integer).unwrap();
            let u0 = b.column(bin, column::Integrality::Integer).unwrap();
            let u1 = b.column(bin, column::Integrality::Integer).unwrap();

            // Every move away from start `[1, 0, 1, 0]` violates `x0 == 1`, so kicks destroy `x0` and fail.
            b.row(
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
            b.row(
                vec![(x0, 1)],
                engine_row::Range::Equal(1),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
            b.row(
                vec![(x0, 1), (u0, -1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
            b.row(
                vec![(x1, 1), (u1, -1)],
                engine_row::Range::AtMost(0),
                row::Origin::Model(row::Tag::new(3)),
            )
            .unwrap();
            let o0 = b.objective(vec![(x0, 10), (x1, 100)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

            let problem = b.build();
            let start = point::Point::new(vec![1, 0, 1, 0]);
            fixture::check_all_feasible(&problem, &start);

            let mut pace_small = job::Pace::idle();
            let mut meter_small = work::Meter::default();
            let runner = post::Post::new(work::Weights::default(), level::Order::FirstOpenOnly);
            let _ = runner.run(
                post::Request {
                    problem: &problem,
                    start: &start,
                    proven_holds: &[],
                    open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                },
                post::Limits {
                    budget: work::Units::new(500),
                    net: net::SafetyNet::Off,
                    pace: &mut pace_small,
                    meter: &mut meter_small,
                },
            );

            let mut pace_large = job::Pace::idle();
            let mut meter_large = work::Meter::default();
            let out = runner.run(
                post::Request {
                    problem: &problem,
                    start: &start,
                    proven_holds: &[],
                    open_rules: &[(level::Id::new(0), level::Rule::Exact)],
                },
                post::Limits {
                    budget: work::Units::new(50_000),
                    net: net::SafetyNet::Off,
                    pace: &mut pace_large,
                    meter: &mut meter_large,
                },
            );
            assert!(out.is_none());
            // Failed kicks must accumulate Place touches and scan entries rather than discarding them.
            assert!(
                meter_large.tally().polished_entries() > meter_small.tally().polished_entries()
            );
        }
    }
}
