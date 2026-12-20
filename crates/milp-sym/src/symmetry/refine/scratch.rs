//! Reusable touched-cell scratch storage for ordered partition refinement.

pub(super) struct RefineScratch {
    target_touched: Vec<usize>,
    is_touched: Vec<bool>,
}

impl RefineScratch {
    pub(super) fn with_capacity(num_verts: usize) -> Self {
        Self {
            target_touched: Vec::new(),
            is_touched: vec![false; num_verts.saturating_add(1)],
        }
    }

    pub(super) fn mark(&mut self, cell: usize) {
        if cell >= self.is_touched.len() {
            self.is_touched.resize(cell.saturating_add(1), false);
        }
        if let Some(flag) = self.is_touched.get_mut(cell)
            && !*flag
        {
            *flag = true;
            self.target_touched.push(cell);
        }
    }

    pub(super) fn clear_marks(&mut self) {
        for &tc in &self.target_touched {
            if let Some(flag) = self.is_touched.get_mut(tc) {
                *flag = false;
            }
        }
        self.target_touched.clear();
    }
}
