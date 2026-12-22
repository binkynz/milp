//! Zero-allocation Pass 1 candidate tracker for Phase II ratio tests.

#[derive(Clone, Copy)]
pub(super) struct Pass1Track {
    buf: [Option<super::super::Leaving>; 32],
    len: usize,
    pub(super) overflow: bool,
    min_tabu_exact: f64,
}

impl Pass1Track {
    pub(super) fn new() -> Pass1Track {
        Pass1Track {
            buf: [None; 32],
            len: 0,
            overflow: false,
            min_tabu_exact: f64::INFINITY,
        }
    }

    #[inline]
    pub(super) fn note_tabu(&mut self, exact: f64) {
        if exact.is_nan() {
            self.overflow = true;
        } else if exact < self.min_tabu_exact {
            self.min_tabu_exact = exact;
        }
    }

    #[inline]
    pub(super) fn prune(&mut self, cap: f64) {
        let mut write = 0_usize;
        for read in 0..self.len {
            let entry = self.buf.get(read).copied().flatten();
            if let Some(item) = entry
                && item.step <= cap
            {
                if write != read
                    && let Some(dst) = self.buf.get_mut(write)
                {
                    *dst = Some(item);
                }
                write += 1;
            }
        }
        self.len = write;
    }

    #[inline]
    pub(super) fn record_standard(&mut self, exact: f64, cap: f64, cand: super::super::Leaving) {
        if self.overflow || exact > cap {
            return;
        }
        if let Some(dst) = self.buf.get_mut(self.len) {
            *dst = Some(cand);
            self.len += 1;
        } else {
            self.prune(cap);
            if let Some(dst) = self.buf.get_mut(self.len) {
                *dst = Some(cand);
                self.len += 1;
            } else {
                self.overflow = true;
            }
        }
    }

    #[inline]
    pub(super) fn record_bland(
        &mut self,
        exact: f64,
        tabu: bool,
        cand: impl FnOnce() -> super::super::Leaving,
    ) {
        if exact.is_nan() {
            self.overflow = true;
            return;
        }
        if tabu {
            if exact < self.min_tabu_exact {
                self.min_tabu_exact = exact;
            }
            return;
        }
        let best_step = self.buf.first().copied().flatten().map(|l| l.step);
        match best_step {
            None => {
                if let Some(dst) = self.buf.first_mut() {
                    *dst = Some(cand());
                    self.len = 1;
                }
            }
            Some(prev_step) if exact < prev_step => {
                if let Some(dst) = self.buf.first_mut() {
                    *dst = Some(cand());
                    self.len = 1;
                }
            }
            Some(prev_step) if exact == prev_step => {
                let c = cand();
                if let Some(slot) = self.buf.first_mut()
                    && slot.is_none_or(|prev| c.var < prev.var)
                {
                    *slot = Some(c);
                }
            }
            Some(_) => {}
        }
    }

    #[inline]
    pub(super) fn resolve(
        &self,
        step_cap: f64,
        is_bland: bool,
    ) -> (Option<super::super::Leaving>, bool) {
        let saw_tabu = self.min_tabu_exact <= step_cap;
        let mut chosen: Option<super::super::Leaving> = None;
        let mut best_alpha_abs = -1.0_f64;
        for item in self.buf.iter().take(self.len).flatten().copied() {
            if item.step > step_cap {
                continue;
            }
            let replace = match chosen {
                None => true,
                Some(prev) => {
                    if is_bland {
                        item.var < prev.var
                    } else {
                        let a_abs = item.alpha.abs();
                        a_abs
                            .total_cmp(&best_alpha_abs)
                            .then_with(|| prev.var.cmp(&item.var))
                            .is_gt()
                    }
                }
            };
            if replace {
                best_alpha_abs = item.alpha.abs();
                chosen = Some(item);
            }
        }
        (chosen, saw_tabu)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::primal::ratio;
    use crate::slot;
    use crate::state::partition;

    fn leaving(pos: u32, var: u32, alpha: f64, step: f64) -> ratio::Leaving {
        ratio::Leaving {
            position: slot::Position::from_slot(pos),
            var: slot::Var::from_slot(var),
            side: partition::Status::Lower,
            alpha,
            step,
            class: ratio::StepClass::of(step),
        }
    }

    #[test]
    fn prune_drops_entries_above_tightened_cap_and_preserves_best_inside() {
        let mut tr = super::Pass1Track::new();
        tr.record_standard(10.0, 10.0, leaving(0, 10, 5.0, 10.0));
        tr.record_standard(4.0, 5.0, leaving(1, 11, 2.0, 4.0));
        tr.record_standard(3.0, 5.0, leaving(2, 12, 1.5, 3.0));
        tr.prune(4.5);

        let (chosen, saw_tabu) = tr.resolve(4.5, false);
        assert!(!saw_tabu);
        assert_eq!(chosen.map(|l| l.var), Some(slot::Var::from_slot(11)));
    }

    #[test]
    fn overflow_triggers_after_32_non_prunable_entries() {
        let mut tr = super::Pass1Track::new();
        for i in 0..32_u32 {
            tr.record_standard(1.0, 10.0, leaving(i, i + 1, 1.0 + f64::from(i), 1.0));
        }
        assert!(!tr.overflow);
        tr.record_standard(1.0, 10.0, leaving(32, 33, 40.0, 1.0));
        assert!(tr.overflow);
    }

    #[test]
    fn note_tabu_respects_exact_step_cap_boundary_and_nan() {
        let mut tr = super::Pass1Track::new();
        tr.note_tabu(5.0);
        assert!(!tr.resolve(4.999, false).1);
        assert!(tr.resolve(5.0, false).1);
        assert!(tr.resolve(6.0, false).1);

        tr.note_tabu(f64::NAN);
        assert!(tr.overflow);
    }

    #[test]
    fn record_bland_breaks_equal_step_ties_by_var_and_tracks_tabu() {
        let mut tr = super::Pass1Track::new();
        tr.record_bland(2.0, false, || leaving(0, 9, 1.0, 2.0));
        tr.record_bland(2.0, false, || leaving(1, 4, 0.5, 2.0));
        tr.record_bland(2.0, true, || leaving(2, 1, 10.0, 2.0));
        tr.record_bland(3.0, false, || leaving(3, 0, 10.0, 3.0));

        let (chosen, saw_tabu) = tr.resolve(2.0, true);
        assert!(saw_tabu);
        assert_eq!(chosen.map(|l| l.var), Some(slot::Var::from_slot(4)));

        // Strictly smaller step resets the winner to None when tabu at that step.
        tr.record_bland(1.0, true, || leaving(4, 2, 1.0, 1.0));
        let (chosen2, saw_tabu2) = tr.resolve(1.0, true);
        assert!(saw_tabu2);
        assert!(chosen2.is_none());

        // NaN sets overflow to force fallback to Pass 2.
        tr.record_bland(f64::NAN, false, || leaving(5, 3, 1.0, f64::NAN));
        assert!(tr.overflow);
    }

    #[test]
    fn standard_tie_breaks_on_alpha_then_smaller_var() {
        let mut tr = super::Pass1Track::new();
        tr.record_standard(1.0, 2.0, leaving(0, 8, -2.0, 1.0));
        tr.record_standard(1.0, 2.0, leaving(1, 3, 2.0, 1.0));
        let (chosen, _) = tr.resolve(2.0, false);
        assert_eq!(chosen.map(|l| l.var), Some(slot::Var::from_slot(3)));
    }
}
