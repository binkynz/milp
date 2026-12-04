use std::cell::RefCell;
use std::rc::Rc;

use milp_search::ledger::kept;
use milp_search::lex;
use milp_search::portfolio;
use milp_search::portfolio::method;
use milp_search::state;

use crate::recorder;

// The slices one run of a level handed out, in order.
pub type Run = Vec<portfolio::Given<method::Kind>>;

// A test hook on one component's case: each run of a level opens a list, and every slice the run
// hands out is appended to it. Its clones share the lists, so the test reads them after the
// session through the one it kept.
#[derive(Clone, Debug, Default)]
pub struct Slices {
    runs: Rc<RefCell<Vec<Run>>>,
}

impl Slices {
    pub fn runs(&self) -> Vec<Run> {
        self.runs.borrow().clone()
    }
}

impl lex::Tap<recorder::Recorder> for Slices {
    fn opened(&mut self) {
        self.runs.borrow_mut().push(Vec::new());
    }

    fn sliced(
        &mut self,
        _state: &state::MipState<kept::Kept<recorder::Recorder>>,
        given: &portfolio::Given<method::Kind>,
    ) {
        if let Some(run) = self.runs.borrow_mut().last_mut() {
            run.push(*given);
        }
    }
}
