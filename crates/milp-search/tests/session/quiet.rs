use milp_search::ledger::kept;
use milp_search::lex::{self, watch};
use milp_search::portfolio;
use milp_search::portfolio::method;
use milp_search::state;

use crate::recorder;

// A session's watcher that keeps nothing: the test reads what each component's state took in
// through its recorder instead.
#[derive(Clone, Copy, Debug, Default)]
pub struct Quiet;

impl<C> watch::Watch<C> for Quiet {
    fn start(&mut self, _index: usize, _components: &[C]) {}

    fn running(&mut self, _index: usize) {}

    fn ran(&mut self, _index: usize, _component: &C) {}

    fn end(&mut self, _components: &[C]) {}
}

impl lex::Observer<recorder::Recorder> for Quiet {
    fn slice(
        &mut self,
        _state: &state::MipState<kept::Kept<recorder::Recorder>>,
        _given: portfolio::Given<method::Kind>,
    ) {
    }

    fn given(&mut self, _given: portfolio::Given<method::Kind>) {}
}
