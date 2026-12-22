//! Intrusive degree-bucket lists and bidirectional Markowitz pivot selection
//! for [`super::Factor::build`].

pub(super) const MARKOWITZ_SEARCH: usize = 8;
const NONE: u32 = u32::MAX;

pub(super) struct Buckets {
    head: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    deg: Vec<u32>,
    min_deg: usize,
}

impl Buckets {
    pub(super) fn new(count: usize) -> Buckets {
        Buckets {
            head: vec![NONE; count + 1],
            prev: vec![NONE; count],
            next: vec![NONE; count],
            deg: vec![NONE; count],
            min_deg: count + 1,
        }
    }

    pub(super) fn insert(&mut self, id: u32, degree: usize) -> Option<()> {
        let idx = id as usize;
        let head = *self.head.get(degree)?;
        *self.deg.get_mut(idx)? = u32::try_from(degree).ok()?;
        *self.prev.get_mut(idx)? = NONE;
        *self.next.get_mut(idx)? = head;
        if head != NONE {
            *self.prev.get_mut(head as usize)? = id;
        }
        *self.head.get_mut(degree)? = id;
        if degree < self.min_deg {
            self.min_deg = degree;
        }
        Some(())
    }

    pub(super) fn remove(&mut self, id: u32) -> Option<()> {
        let idx = id as usize;
        let degree = *self.deg.get(idx)?;
        if degree == NONE {
            return Some(());
        }
        let prev = *self.prev.get(idx)?;
        let next = *self.next.get(idx)?;
        if prev != NONE {
            *self.next.get_mut(prev as usize)? = next;
        } else {
            *self.head.get_mut(degree as usize)? = next;
        }
        if next != NONE {
            *self.prev.get_mut(next as usize)? = prev;
        }
        *self.prev.get_mut(idx)? = NONE;
        *self.next.get_mut(idx)? = NONE;
        *self.deg.get_mut(idx)? = NONE;
        Some(())
    }

    pub(super) fn update(&mut self, id: u32, new_degree: usize) -> Option<()> {
        let cur = *self.deg.get(id as usize)?;
        if cur != NONE && cur as usize == new_degree {
            return Some(());
        }
        self.remove(id)?;
        self.insert(id, new_degree)
    }

    fn min_nonempty(&mut self) -> Option<(usize, u32)> {
        while let Some(&h) = self.head.get(self.min_deg) {
            if h != NONE {
                return Some((self.min_deg, h));
            }
            self.min_deg += 1;
        }
        None
    }

    fn take_smallest(&mut self, limit: usize, out: &mut Vec<(usize, u32)>) {
        out.clear();
        let _ = self.min_nonempty();
        let mut d = self.min_deg;
        while out.len() < limit {
            let Some(&mut_head) = self.head.get(d) else {
                break;
            };
            let mut cur = mut_head;
            while cur != NONE && out.len() < limit {
                out.push((d, cur));
                cur = self.next.get(cur as usize).copied().unwrap_or(NONE);
            }
            d += 1;
        }
    }
}

pub(super) struct MarkowitzView<'a> {
    pub(super) rows: &'a [Vec<(u32, u64)>],
    pub(super) row_active: &'a [bool],
    pub(super) cols: &'a [Vec<u32>],
    pub(super) col_deg: &'a [u32],
}

#[derive(Clone, Copy)]
struct MarkowitzCandidate {
    score: usize,
    tie_deg: usize,
    c_minus: usize,
    row: u32,
    col: u32,
}

impl MarkowitzCandidate {
    #[inline]
    fn key(self) -> (usize, usize, usize, u32, u32) {
        (self.score, self.tie_deg, self.c_minus, self.row, self.col)
    }
}

pub(super) fn select_pivot(
    view: &MarkowitzView<'_>,
    row_buckets: &mut Buckets,
    col_buckets: &mut Buckets,
    candidates: &mut Vec<(usize, u32)>,
) -> Option<(u32, u32)> {
    let (r_len, r_idx) = row_buckets.min_nonempty()?;
    let (c_len, c_idx) = col_buckets.min_nonempty()?;
    if r_len == 0 || c_len == 0 {
        return None;
    }
    if r_len == 1 {
        let &(pivot_col, _) = view.rows.get(r_idx as usize)?.first()?;
        return Some((r_idx, pivot_col));
    }
    if c_len == 1 {
        for &r in view.cols.get(c_idx as usize)? {
            let r_u = r as usize;
            if *view.row_active.get(r_u)? && view.rows.get(r_u)?.iter().any(|&(c, _)| c == c_idx) {
                return Some((r, c_idx));
            }
        }
        return None;
    }

    let min_r_minus = r_len - 1;
    let min_c_minus = c_len - 1;
    let theoretical_min = min_r_minus.saturating_mul(min_c_minus);
    let mut best: Option<MarkowitzCandidate> = None;

    if r_len <= c_len {
        scan_row_candidates(view, row_buckets, candidates, min_c_minus, false, &mut best)?;
        if best.is_none_or(|prev| prev.score > theoretical_min) {
            scan_col_candidates(view, col_buckets, candidates, min_r_minus, true, &mut best)?;
        }
    } else {
        scan_col_candidates(view, col_buckets, candidates, min_r_minus, false, &mut best)?;
        if best.is_none_or(|prev| prev.score > theoretical_min) {
            scan_row_candidates(view, row_buckets, candidates, min_c_minus, true, &mut best)?;
        }
    }

    best.map(|cand| (cand.row, cand.col))
}

fn scan_row_candidates(
    view: &MarkowitzView<'_>,
    row_buckets: &mut Buckets,
    candidates: &mut Vec<(usize, u32)>,
    min_c_minus: usize,
    strict_improve: bool,
    best: &mut Option<MarkowitzCandidate>,
) -> Option<()> {
    row_buckets.take_smallest(MARKOWITZ_SEARCH, candidates);
    for &(len, r) in candidates.iter() {
        let r_minus = len.saturating_sub(1);
        let lb = r_minus.saturating_mul(min_c_minus);
        if best.is_some_and(|prev| {
            if strict_improve {
                lb >= prev.score
            } else {
                lb > prev.score
            }
        }) {
            break;
        }
        let row = view.rows.get(r as usize)?;
        for &(c, _) in row {
            let c_minus = (*view.col_deg.get(c as usize)? as usize).saturating_sub(1);
            let cand = MarkowitzCandidate {
                score: r_minus.saturating_mul(c_minus),
                tie_deg: r_minus.saturating_add(c_minus),
                c_minus,
                row: r,
                col: c,
            };
            if best.is_none_or(|prev| cand.key() < prev.key()) {
                *best = Some(cand);
            }
        }
    }

    Some(())
}

fn scan_col_candidates(
    view: &MarkowitzView<'_>,
    col_buckets: &mut Buckets,
    candidates: &mut Vec<(usize, u32)>,
    min_r_minus: usize,
    strict_improve: bool,
    best: &mut Option<MarkowitzCandidate>,
) -> Option<()> {
    col_buckets.take_smallest(MARKOWITZ_SEARCH, candidates);
    for &(len, c) in candidates.iter() {
        let c_minus = len.saturating_sub(1);
        let lb = min_r_minus.saturating_mul(c_minus);
        if best.is_some_and(|prev| {
            if strict_improve {
                lb >= prev.score
            } else {
                lb > prev.score
            }
        }) {
            break;
        }
        for &r in view.cols.get(c as usize)? {
            let r_idx = r as usize;
            if !*view.row_active.get(r_idx)? {
                continue;
            }
            let row = view.rows.get(r_idx)?;
            let r_minus = row.len().saturating_sub(1);
            let cand = MarkowitzCandidate {
                score: r_minus.saturating_mul(c_minus),
                tie_deg: r_minus.saturating_add(c_minus),
                c_minus,
                row: r,
                col: c,
            };
            if best.is_some_and(|prev| cand.key() >= prev.key()) {
                continue;
            }
            if !row.iter().any(|&(col, _)| col == c) {
                continue;
            }
            *best = Some(cand);
        }
    }

    Some(())
}
