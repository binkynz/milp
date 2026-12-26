//! Cover selection and DP-exact lifting for GUB-partitioned knapsack cover cuts.

use milp_model::kernel::{cut, structure};

use super::dp;
use crate::env as separate;
use crate::families::knapsack;

#[derive(Default)]
pub(super) struct GubLiftScratch {
    dp: dp::DpScratch,
    cands: Vec<super::GubCandidate>,
    taken: Vec<super::GubCandidate>,
    minimal: Vec<super::GubCandidate>,
    /// Groups of one lifting stage by their largest value, with the item each leaves out.
    ranked: Vec<(f64, usize, Option<usize>)>,
    f1_lifted: Vec<(structure::BinaryLiteral, i128, i128)>,
    item_lp_buf: Vec<(f64, structure::BinaryLiteral, i128)>,
    active_buf: Vec<knapsack::Item>,
    entries_buf: Vec<(structure::BinaryLiteral, i128, i128)>,
    lifted_by_group: Vec<Vec<(structure::BinaryLiteral, i128, i128)>>,
}

pub(super) fn lift_gub_cover(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &mut separate::SupportBaseLookup<'_>,
    knapsack_data: &knapsack::BinaryKnapsack,
    groups: &[super::GubGroup],
    input: super::GubCoverInput<'_>,
    scratch: &mut GubLiftScratch,
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = env.control.settings.knapsack;
    if input.capacity < 0
        || input.cand_indices.len() < 2
        || input.f1.len() > cfg.max_f1.as_usize()
        || env.must_stop(*work)
    {
        return None;
    }
    let fix_tol = crate::settings::ppm_to_f64(cfg.fix_tol);
    super::select_minimal_cover(
        env.relaxation.point,
        groups,
        &input,
        fix_tol,
        &mut scratch.cands,
        &mut scratch.taken,
        &mut scratch.minimal,
    )?;

    let size = scratch.minimal.len();
    let has_f1 = !input.f1.is_empty();
    let dp_len = if has_f1 {
        cfg.max_dp_rhs.as_usize()
    } else {
        size
    };
    if size < 2 || size > cfg.max_dp_cover.as_usize() || (has_f1 && size >= dp_len) {
        return None;
    }
    let mut lift = GubLift {
        env,
        groups,
        fix_tol,
        window: dp::GubLiftWindow {
            rhs: i128::try_from(size).ok()?.checked_sub(1)?,
            cap_cur: input.capacity,
            dp_len,
            dp_len_i128: i128::try_from(dp_len).ok()?,
            has_f1,
        },
        scratch,
        deferred: Vec::new(),
        work,
    };
    lift.start_from_cover();
    lift.lift_cover_groups()?;
    let idle_groups = lift.lift_other_groups(input.cand_indices)?;
    // Down-lift `F1` variables before `F0` up-lifting so `dp` avoids `F0` inflation.
    lift.down_lift(input.f1)?;
    lift.lift_deferred(&idle_groups)?;

    lift.finish(base_lookup, knapsack_data)
}

/// Sequential lifting of one minimal cover over the groups of the partition.
struct GubLift<'a> {
    env: &'a separate::SeparationEnv<'a>,
    groups: &'a [super::GubGroup],
    fix_tol: f64,
    window: dp::GubLiftWindow,
    scratch: &'a mut GubLiftScratch,
    /// Items near zero by group, lifted last when some variables were fixed at one.
    deferred: Vec<(usize, Vec<knapsack::Item>)>,
    work: &'a mut u64,
}

impl GubLift<'_> {
    fn live(&self) -> Option<()> {
        (!self.env.must_stop(*self.work)).then_some(())
    }

    /// Resets the tables and enters the cover representatives with coefficient one.
    fn start_from_cover(&mut self) {
        let scratch = &mut *self.scratch;
        scratch.dp.reset_main(self.window.dp_len);
        scratch.f1_lifted.clear();
        for entries in &mut scratch.lifted_by_group {
            entries.clear();
        }
        if scratch.lifted_by_group.len() < self.groups.len() {
            scratch
                .lifted_by_group
                .resize_with(self.groups.len(), Vec::new);
        }
        for cand in &scratch.minimal {
            if let Some(entries) = scratch.lifted_by_group.get_mut(cand.g_idx) {
                entries.push((cand.rep_lit, 1, cand.rep_w));
            }
            knapsack::lift::dp_insert(&mut scratch.dp.dp, 1, cand.rep_w);
            *self.work = self
                .work
                .saturating_add(knapsack::lift::dp_scan_ops(self.window.dp_len));
        }
    }

    /// Lifts the remaining items of the cover groups.
    fn lift_cover_groups(&mut self) -> Option<()> {
        let mut ranked = std::mem::take(&mut self.scratch.ranked);
        ranked.clear();
        for cand in &self.scratch.minimal {
            if self.groups.get(cand.g_idx)?.items.len() > 1 {
                ranked.push(self.rank_group(cand.g_idx, Some(cand.rep_pos))?);
            }
        }
        sort_ranked(&mut ranked);
        for &(_, g_idx, skip_pos) in &ranked {
            self.load_items(g_idx, skip_pos)?;
            if self.scratch.active_buf.is_empty() {
                continue;
            }
            self.live()?;
            self.lift_beside_entries(g_idx)?;
            self.commit_beside_entries(g_idx);
        }
        self.scratch.ranked = ranked;
        Some(())
    }

    /// Lifts the groups outside the cover, returning those whose items are all near zero.
    fn lift_other_groups(&mut self, cand_indices: &[usize]) -> Option<Vec<usize>> {
        let mut ranked = std::mem::take(&mut self.scratch.ranked);
        ranked.clear();
        for &g_idx in cand_indices {
            if !self.has_entries(g_idx) {
                ranked.push(self.rank_group(g_idx, None)?);
            }
        }
        sort_ranked(&mut ranked);
        let mut idle_groups = Vec::new();
        for &(max_lp, g_idx, _) in &ranked {
            if max_lp < self.fix_tol {
                idle_groups.push(g_idx);
                continue;
            }
            self.load_items(g_idx, None)?;
            if self.scratch.active_buf.is_empty() {
                continue;
            }
            self.live()?;
            self.lift_group(g_idx)?;
        }
        self.scratch.ranked = ranked;

        Some(idle_groups)
    }

    /// Restores the variables fixed at one, raising the right-hand side with their coefficients.
    fn down_lift(&mut self, f1: &[knapsack::Item]) -> Option<()> {
        let dp_len = self.window.dp_len;
        for &(lit, weight) in f1 {
            self.live()?;
            self.window.cap_cur = self.window.cap_cur.checked_add(weight)?;
            let table = &mut self.scratch.dp.dp;
            let beta =
                knapsack::lift::dp_down_lift(table, dp_len, self.window.rhs, self.window.cap_cur)?;
            *self.work = self
                .work
                .saturating_add(knapsack::lift::dp_scan_ops(dp_len));
            self.window.rhs = self.window.rhs.checked_add(beta)?;
            if beta > 0 {
                self.scratch.f1_lifted.push((lit, beta, weight));
                if let Ok(step) = usize::try_from(beta) {
                    knapsack::lift::dp_insert(table, step, weight);
                    *self.work = self
                        .work
                        .saturating_add(knapsack::lift::dp_scan_ops(dp_len));
                }
            }
        }
        Some(())
    }

    /// Lifts the near-zero items of the groups seen so far, then every item of `idle_groups`.
    fn lift_deferred(&mut self, idle_groups: &[usize]) -> Option<()> {
        for (g_idx, items) in std::mem::take(&mut self.deferred) {
            self.live()?;
            self.scratch.active_buf = items;
            self.lift_group(g_idx)?;
        }
        for &g_idx in idle_groups {
            self.live()?;
            self.sort_items(g_idx, None)?;
            self.scratch.active_buf.clear();
            self.scratch
                .active_buf
                .extend(self.scratch.item_lp_buf.iter().map(|&(_, lit, w)| (lit, w)));
            self.lift_group(g_idx)?;
        }
        Some(())
    }

    fn has_entries(&self, g_idx: usize) -> bool {
        self.scratch
            .lifted_by_group
            .get(g_idx)
            .is_some_and(|entries| !entries.is_empty())
    }

    fn rank_group(
        &self,
        g_idx: usize,
        skip_pos: Option<usize>,
    ) -> Option<(f64, usize, Option<usize>)> {
        let items = &self.groups.get(g_idx)?.items;
        let max_lp = items
            .iter()
            .enumerate()
            .filter(|&(pos, _)| skip_pos != Some(pos))
            .map(|(_, &(lit, _))| separate::literal_value(lit, self.env.relaxation.point))
            .fold(0.0_f64, f64::max);

        Some((max_lp, g_idx, skip_pos))
    }

    fn sort_items(&mut self, g_idx: usize, skip_pos: Option<usize>) -> Option<()> {
        super::fill_sorted_items_desc(
            &self.groups.get(g_idx)?.items,
            self.env.relaxation.point,
            &mut self.scratch.item_lp_buf,
            skip_pos,
        );
        Some(())
    }

    /// Loads the items of a group to lift now, deferring those near zero.
    fn load_items(&mut self, g_idx: usize, skip_pos: Option<usize>) -> Option<()> {
        self.sort_items(g_idx, skip_pos)?;
        let mut near_zero = Vec::new();
        super::split_active_and_f0(
            &self.scratch.item_lp_buf,
            self.window.has_f1,
            self.fix_tol,
            &mut self.scratch.active_buf,
            &mut near_zero,
        );
        if !near_zero.is_empty() {
            self.deferred.push((g_idx, near_zero));
        }
        Some(())
    }

    /// Up-lifts the loaded items of a group.
    fn lift_group(&mut self, g_idx: usize) -> Option<()> {
        if self.has_entries(g_idx) {
            if self.lift_beside_entries(g_idx)? {
                self.commit_beside_entries(g_idx);
            }
            return Some(());
        }
        let scratch = &mut *self.scratch;
        scratch.entries_buf.clear();
        if dp::up_lift_group_items(
            &scratch.dp.dp,
            &self.window,
            &scratch.active_buf,
            &mut scratch.entries_buf,
        )? {
            dp::gub_dp_insert_with_scratch(
                &mut scratch.dp.dp,
                &scratch.entries_buf,
                &mut scratch.dp.next,
                self.work,
            );
            if let Some(entries) = scratch.lifted_by_group.get_mut(g_idx) {
                std::mem::swap(entries, &mut scratch.entries_buf);
            }
        }
        Some(())
    }

    /// Up-lifts the loaded items beside the entries their group already has, over a table that
    /// leaves the group out. Returns whether any item received a coefficient.
    fn lift_beside_entries(&mut self, g_idx: usize) -> Option<bool> {
        let scratch = &mut *self.scratch;
        dp::rebuild_dp_without_group_into(
            self.window.dp_len,
            g_idx,
            &scratch.lifted_by_group,
            &scratch.f1_lifted,
            &mut scratch.dp.alt,
            &mut scratch.dp.next,
            self.work,
        );
        scratch.entries_buf.clear();
        scratch
            .entries_buf
            .extend_from_slice(scratch.lifted_by_group.get(g_idx)?);

        dp::up_lift_group_items(
            &scratch.dp.alt,
            &self.window,
            &scratch.active_buf,
            &mut scratch.entries_buf,
        )
    }

    /// Makes the entries and table of [`Self::lift_beside_entries`] current.
    fn commit_beside_entries(&mut self, g_idx: usize) {
        let scratch = &mut *self.scratch;
        dp::gub_dp_insert_with_scratch(
            &mut scratch.dp.alt,
            &scratch.entries_buf,
            &mut scratch.dp.next,
            self.work,
        );
        std::mem::swap(&mut scratch.dp.dp, &mut scratch.dp.alt);
        if let Some(entries) = scratch.lifted_by_group.get_mut(g_idx) {
            std::mem::swap(entries, &mut scratch.entries_buf);
        }
    }

    /// Builds the cut, adding the clique behind every group with more than one lifted item.
    fn finish(
        self,
        base_lookup: &separate::SupportBaseLookup<'_>,
        knapsack_data: &knapsack::BinaryKnapsack,
    ) -> Option<cut::Cut> {
        let env = self.env;
        let mut row_premises = knapsack_data.row_premises.clone();
        let mut validity = knapsack_data.validity;
        let mut lifted: Vec<knapsack::Item> = Vec::new();
        for (g_idx, entries) in self.scratch.lifted_by_group.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            if entries.len() >= 2
                && let Some(cid) = self.groups.get(g_idx)?.clique_idx
                && let Some(rec) = env.model.structure.cliques.records().get(cid)
            {
                validity = separate::join_validity(validity, rec.validity, env.scope.lineage)?;
                if let Some(support) = rec.support
                    && let Some((rows, row_validity)) =
                        base_lookup.row_premises_from_support(env, support, &rec.members)
                {
                    validity = separate::join_validity(validity, row_validity, env.scope.lineage)?;
                    row_premises.extend(rows);
                }
            }
            lifted.extend(entries.iter().map(|&(lit, alpha, _)| (lit, alpha)));
        }
        lifted.extend(
            self.scratch
                .f1_lifted
                .iter()
                .map(|&(lit, beta, _)| (lit, beta)),
        );

        knapsack::lift::build_knapsack_cut(
            env,
            &row_premises,
            &knapsack_data.bound_premises,
            validity,
            lifted,
            self.window.rhs,
        )
    }
}

/// Orders groups by descending value, then index.
fn sort_ranked(ranked: &mut [(f64, usize, Option<usize>)]) {
    ranked.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));
}
