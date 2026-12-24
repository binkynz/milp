//! Row activity spans cached across one sweep.

use milp_core::clock;

use super::super::{math, working};
use super::subst::edit;

/// Activity spans by row, dense because sweeps look them up once per incidence.
pub(crate) struct SpanCache {
    /// One-based position in `spans` by row, or empty when nothing is kept.
    index: Vec<usize>,
    /// Known spans; the inner `None` marks an activity outside `i128`.
    spans: Vec<Option<Option<math::Span>>>,
}

impl SpanCache {
    /// Cache over the first `num_rows` rows.
    pub(crate) fn new(num_rows: usize) -> Self {
        Self {
            index: vec![0; num_rows],
            spans: Vec::new(),
        }
    }

    /// Keeps nothing, for callers that visit each row once.
    pub(crate) const fn pass_through() -> Self {
        Self {
            index: Vec::new(),
            spans: Vec::new(),
        }
    }

    fn entry_mut(&mut self, r_idx: usize) -> Option<&mut Option<Option<math::Span>>> {
        let at = self.index.get(r_idx)?.checked_sub(1)?;
        self.spans.get_mut(at)
    }

    pub(crate) fn insert(&mut self, r_idx: usize, span: Option<math::Span>) {
        if let Some(entry) = self.entry_mut(r_idx) {
            *entry = Some(span);
        } else if let Some(at) = self.index.get_mut(r_idx) {
            self.spans.push(Some(span));
            *at = self.spans.len();
        }
    }

    pub(crate) fn forget(&mut self, r_idx: usize) {
        if let Some(entry) = self.entry_mut(r_idx) {
            *entry = None;
        }
    }

    /// Span of row `r_idx`, including any deferred insertions in `pending`, computed on a miss.
    pub(crate) fn span_with_pending(
        &mut self,
        ws: &working::Working,
        r_idx: usize,
        pending: &[(u32, i64)],
        clock: &mut clock::DetClock,
    ) -> Option<math::Span> {
        if let Some(&mut Some(known)) = self.entry_mut(r_idx) {
            return known;
        }
        let row = ws.form.rows.get(r_idx)?;
        let len = row.terms.len().saturating_add(pending.len());
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let base = math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens);
        let computed = if pending.is_empty() {
            base
        } else {
            let extra = math::Span::over(pending, &ws.cols.boxes, &ws.cols.opens);
            base.zip(extra).and_then(|(b, e)| b.plus(e))
        };
        self.insert(r_idx, computed);

        computed
    }

    /// Span of row `r_idx`, computed on a miss.
    pub(crate) fn span(
        &mut self,
        ws: &working::Working,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) -> Option<math::Span> {
        self.span_with_pending(ws, r_idx, &[], clock)
    }

    /// Carries cached spans over `rewrites`: edited rows are adjusted, rebuilt rows forgotten.
    ///
    /// The boxes must be those the cached spans were computed from.
    pub(crate) fn follow(&mut self, ws: &working::Working, rewrites: &[edit::RowRewrite]) {
        for rewrite in rewrites {
            let Some(entry) = self.entry_mut(rewrite.row) else {
                continue;
            };
            *entry = match (entry.take(), &rewrite.edits) {
                (Some(Some(span)), Some(edits)) => edits
                    .iter()
                    .try_fold(span, |acc, edit| {
                        let idx = edit.slot as usize;
                        let bounds = *ws.cols.boxes.get(idx)?;
                        let open = *ws.cols.opens.get(idx)?;
                        let added = math::Span::over(
                            &[(edit.slot, edit.new)],
                            &ws.cols.boxes,
                            &ws.cols.opens,
                        )?;
                        acc.without_term(edit.old, bounds, open)?.plus(added)
                    })
                    .map(Some),
                _ => None,
            };
        }
    }
}
