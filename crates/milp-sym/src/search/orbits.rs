//! Lazy union-find stabilizer orbit forests for backtracking symmetry search.

use super::verify;

/// Sentinel marking an unmerged slot in [`SparseOrbitForest::parent`] and `rep`.
const UNMERGED: u32 = u32::MAX;

/// Lazy-allocated union-find forest for per-depth stabilizer orbits.
///
/// Backing vectors stay empty until the first merge at that depth and grow
/// only to the largest merged active column index. Modified indices are
/// recorded in `dirty` so `reset()` runs in `O(|merged|)` rather than
/// clearing the full capacity.
struct SparseOrbitForest {
    parent: Vec<u32>,
    rep: Vec<u32>,
    rank: Vec<u16>,
    dirty: Vec<u32>,
}

impl SparseOrbitForest {
    const fn new() -> Self {
        Self {
            parent: Vec::new(),
            rep: Vec::new(),
            rank: Vec::new(),
            dirty: Vec::new(),
        }
    }

    fn ensure_len(&mut self, needed: usize) {
        if needed > self.parent.len() {
            self.parent.resize(needed, UNMERGED);
            self.rep.resize(needed, UNMERGED);
            self.rank.resize(needed, 0);
        }
    }

    fn mark_dirty(&mut self, id: u32) {
        let idx = id as usize;
        if let Some(p) = self.parent.get_mut(idx)
            && *p == UNMERGED
        {
            *p = id;
            if let Some(r) = self.rep.get_mut(idx) {
                *r = id;
            }
            if let Some(rk) = self.rank.get_mut(idx) {
                *rk = 0;
            }
            self.dirty.push(id);
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while let Some(&p) = self.parent.get(root as usize) {
            if p == UNMERGED || p == root {
                break;
            }
            root = p;
        }
        while x != root {
            let Some(&next) = self.parent.get(x as usize) else {
                break;
            };
            if next == UNMERGED || next == root {
                break;
            }
            if let Some(p) = self.parent.get_mut(x as usize) {
                *p = root;
            }
            x = next;
        }

        root
    }

    fn representative(&mut self, x: u32) -> u32 {
        let r = self.find(x);
        match self.parent.get(r as usize).copied() {
            Some(p) if p != UNMERGED => self.rep.get(r as usize).copied().unwrap_or(r),
            _ => r,
        }
    }

    fn merge(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        // `UNMERGED` (`u32::MAX`) and `checked_add` overflow are unreachable because
        // `SymGraph` rejects vertex counts >= `u32::MAX`; skipping only loses pruning.
        if ra == rb || ra == UNMERGED || rb == UNMERGED {
            return false;
        }
        let max_id = ra.max(rb) as usize;
        let Some(needed) = max_id.checked_add(1) else {
            return false;
        };
        self.ensure_len(needed);
        self.mark_dirty(ra);
        self.mark_dirty(rb);

        let rank_a = self.rank.get(ra as usize).copied().unwrap_or(0);
        let rank_b = self.rank.get(rb as usize).copied().unwrap_or(0);
        let rep_a = self.rep.get(ra as usize).copied().unwrap_or(ra);
        let rep_b = self.rep.get(rb as usize).copied().unwrap_or(rb);
        let min_rep = rep_a.min(rep_b);

        if rank_a < rank_b {
            if let Some(p) = self.parent.get_mut(ra as usize) {
                *p = rb;
            }
            if let Some(rp) = self.rep.get_mut(rb as usize) {
                *rp = min_rep;
            }
        } else {
            if let Some(p) = self.parent.get_mut(rb as usize) {
                *p = ra;
            }
            if let Some(rp) = self.rep.get_mut(ra as usize) {
                *rp = min_rep;
            }
            if rank_a == rank_b
                && let Some(rk) = self.rank.get_mut(ra as usize)
            {
                *rk = rk.saturating_add(1);
            }
        }

        true
    }

    fn reset(&mut self) {
        for id in self.dirty.drain(..) {
            if let Some(p) = self.parent.get_mut(id as usize) {
                *p = UNMERGED;
            }
        }
    }

    fn merge_permutation(&mut self, perm: &verify::Permutation, active: &super::ActiveColumnMap) {
        // Every verified automorphism preserves initial 1-WL singleton cells, so moved
        // columns always have an active id; skipping only loses pruning, never soundness.
        for &(c, img) in &perm.support {
            if let (Some(ia), Some(ib)) = (active.active_id(c), active.active_id(img)) {
                self.merge(ia, ib);
            }
        }
    }
}

struct DepthOrbit {
    forest: SparseOrbitForest,
    cursor: usize,
}

/// Lazy per-depth stabilizer orbit tracker storing a `(limit, gen_idx)` event log.
///
/// Generators are merged into a depth's forest only when backtracking actually
/// revisits that depth and inspects a subsequent candidate vertex.
pub(super) struct OrbitTracker {
    depths: Vec<DepthOrbit>,
    events: Vec<(usize, usize)>,
}

impl OrbitTracker {
    pub(super) const fn new() -> Self {
        Self {
            depths: Vec::new(),
            events: Vec::new(),
        }
    }

    pub(super) fn depth_len(&self) -> usize {
        self.depths.len()
    }

    pub(super) fn reset_depth(&mut self, depth: usize) {
        let cursor = self.events.len();
        if self.depths.len() <= depth {
            self.depths
                .resize_with(depth.saturating_add(1), || DepthOrbit {
                    forest: SparseOrbitForest::new(),
                    cursor,
                });
        } else if let Some(slot) = self.depths.get_mut(depth) {
            slot.forest.reset();
            slot.cursor = cursor;
        }
    }

    pub(super) fn record_event(&mut self, limit: usize, gen_idx: usize) {
        self.events.push((limit, gen_idx));
    }

    pub(super) fn representative_at(
        &mut self,
        depth: usize,
        v_id: u32,
        generators: &[verify::Permutation],
        active: &super::ActiveColumnMap,
    ) -> u32 {
        // Missing `depth` or `gen_idx` is unreachable (`reset_depth(depth)` runs before
        // `representative_at`, and `gen_idx` is appended to `generators` before recording);
        // falling back without merging only loses pruning, never soundness.
        let Some(slot) = self.depths.get_mut(depth) else {
            return v_id;
        };
        if slot.cursor < self.events.len() {
            if let Some(pending) = self.events.get(slot.cursor..) {
                for &(limit, gen_idx) in pending {
                    if depth < limit
                        && let Some(perm) = generators.get(gen_idx)
                    {
                        slot.forest.merge_permutation(perm, active);
                    }
                }
            }
            slot.cursor = self.events.len();
        }

        slot.forest.representative(v_id)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sparse_orbit_forest_merges_compresses_and_resets_lazily() {
        let mut s = super::SparseOrbitForest::new();
        assert!(s.parent.is_empty());
        assert_eq!(s.representative(42), 42);
        assert!(s.parent.is_empty());

        assert!(s.merge(0, 1));
        assert!(s.merge(1, 2));
        assert!(!s.merge(0, 2));
        assert!(s.merge(4, 5));
        assert_eq!(s.representative(2), 0);
        assert_eq!(s.representative(5), 4);
        assert_eq!(s.dirty.len(), 5);

        s.reset();
        assert!(s.dirty.is_empty());
        for i in 0..12_u32 {
            assert_eq!(s.representative(i), i);
        }

        // Re-merging after reset produces clean representatives with no stale rank/rep.
        assert!(s.merge(5, 2));
        assert_eq!(s.representative(5), 2);
        assert_eq!(s.representative(2), 2);

        // Verify a previously merged slot (`5`, which had rep `2`) resets cleanly to rep `5`.
        s.reset();
        assert!(s.merge(5, 7));
        assert_eq!(s.representative(7), 5);
    }
}
