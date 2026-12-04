//! Shared formation pipeline coordinating lowering, column stage, and search presolve.

use std::cell::OnceCell;
use std::rc::Rc;
use std::sync::Arc;

use milp_core::control::{job, work};
use milp_core::invariant;
use milp_core::model::problem;
use milp_core::presolve::{postsolve, settings};
use milp_core::space::{self, acceptor, hold, method, start};

use crate::formation::{self, cache};
use crate::ledger::{self, kept};
use crate::lex::post;
use crate::member::{self, crushed, search};
use crate::portfolio::preset;

/// Shared build pipeline handing every portfolio member and post-member pass a consistent view
/// of one lowered problem, optional column stage, and search presolve.
pub struct Pipeline<'p, L, A> {
    cache: cache::Cache<'p, L>,
    factory: formation::Factory<'p, L, A>,
    start: Option<Rc<start::Keyed>>,
    holds: Rc<OnceCell<Rc<member::Holds>>>,
}

impl<'p, L, A> Clone for Pipeline<'p, L, A> {
    fn clone(&self) -> Pipeline<'p, L, A> {
        Pipeline {
            cache: self.cache.clone(),
            factory: Rc::clone(&self.factory),
            start: self.start.clone(),
            holds: Rc::clone(&self.holds),
        }
    }
}

impl<'p, L, A> Pipeline<'p, L, A>
where
    L: method::Emitted + 'p,
    A: acceptor::Acceptor + hold::HoldLowering + space::Space + 'p,
{
    /// Builds a pipeline from deferred `lower`, optional column `stage`, search `presolve`
    /// settings, domain `factory`, optional keyed warm-start basis, and optional job limit.
    pub fn new(
        lower: formation::Lower<'p, L>,
        stage: &formation::Stage<L>,
        presolve: settings::Settings,
        factory: formation::Factory<'p, L, A>,
        (start, job): (Option<Rc<start::Keyed>>, Option<(job::Job, work::Grain)>),
    ) -> Pipeline<'p, L, A> {
        Pipeline {
            cache: cache::Cache::new(lower, stage, presolve, job),
            factory,
            start,
            holds: Rc::new(OnceCell::new()),
        }
    }

    /// Returns the lowering and its contiguous problem copy, building once on first access
    /// without charging any reader.
    pub fn relaxation(&self) -> Result<(&Arc<L>, &Arc<problem::MipProblem>), formation::Error> {
        self.cache.relaxation()
    }

    /// Keys `basis` against the search problem's retained column and row keys so warm-starts can
    /// reuse it across reductions.
    pub fn lent(&self, basis: &start::Start) -> Result<start::Keyed, formation::Error> {
        let ready = self.reduced()?;

        Ok(start::Keyed::read(basis, &ready.problem))
    }

    /// Builds a [`preset::Portfolio`] wired to this pipeline, appending caller-supplied `last`
    /// members at the end of the member line-up.
    pub fn portfolio<D>(
        &self,
        last: Vec<Box<dyn member::Member<kept::Kept<D>> + 'p>>,
    ) -> preset::Portfolio<'p, formation::Layered<A>, D>
    where
        D: ledger::Hook<Witness = A::Witness> + 'p,
    {
        let maker = self.clone();

        preset::Portfolio {
            build: Rc::new(move || maker.build()),
            search: self.search(),
            last,
            original: self.original(),
            post_polish: self
                .cache
                .has_families()
                .then(|| Box::new(post::Lns::default()) as Box<dyn post::PostPolish + 'p>),
        }
    }

    /// Returns the deferred search formation closure over the presolved stage problem.
    pub fn search(&self) -> search::Form<'p, formation::Layered<A>> {
        let pipeline = self.clone();

        Box::new(move || pipeline.searched())
    }

    /// Returns the cached search problem and both postsolve maps without triggering a new build.
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn layers(
        &self,
    ) -> Option<(
        Arc<problem::MipProblem>,
        Arc<postsolve::Postsolve>,
        Arc<postsolve::Postsolve>,
    )> {
        self.cache.layers()
    }

    fn original(&self) -> member::Original<'p> {
        let pipeline = self.clone();

        Box::new(move || {
            let (lowered, problem) = match pipeline.cache.relaxation() {
                Ok((lowered, problem)) => (Arc::clone(lowered), Arc::clone(problem)),
                Err(formation::Error::Unreachable) => return Ok(None),
                Err(formation::Error::Invariant(error)) => return Err(error),
            };
            let stage = match pipeline.cache.staged() {
                Ok((_, stage)) => stage,
                Err(formation::Error::Unreachable) => return Ok(None),
                Err(formation::Error::Invariant(error)) => return Err(error),
            };
            let acceptor = pipeline.acceptor(&lowered)?;

            Ok(Some((problem, member::Held::new(Rc::new(acceptor)), stage)))
        })
    }

    fn searched(&self) -> Result<method::Formed<formation::Layered<A>>, invariant::Error> {
        let ready = match self.reduced() {
            Ok(ready) => ready,
            Err(formation::Error::Unreachable) => return Ok(method::Formed::Unreachable),
            Err(formation::Error::Invariant(error)) => return Err(error),
        };
        let layered = self.layered(ready.lowered, ready.stage, ready.outer)?;
        let Some(keyed) = &self.start else {
            return Ok(method::Formed::Ready(ready.problem, layered, ready.read));
        };
        let start = keyed.start(&ready.problem);

        Ok(method::Formed::Started(
            ready.problem,
            layered,
            ready.read,
            start,
        ))
    }

    fn build(&self) -> member::Build<'p, formation::Layered<A>> {
        let pipeline = self.clone();

        Box::new(move || {
            let (lowered, mip, stage, outer, entries) = match pipeline.cache.own() {
                Ok(ready) => (
                    Arc::clone(ready.lowered),
                    ready.problem,
                    ready.stage,
                    ready.outer,
                    ready.read.entries,
                ),
                Err(formation::Error::Unreachable) => return Ok(None),
                Err(formation::Error::Invariant(error)) => return Err(error),
            };
            let acceptor = pipeline.layered(&lowered, stage, outer)?;

            Ok(Some((mip, acceptor, entries)))
        })
    }

    fn reduced(&self) -> Result<cache::Ready<'_, L>, formation::Error> {
        self.cache
            .reduced(|lowered, stage| Ok(crushed::Crushed::new(self.acceptor(lowered)?, stage)))
    }

    // The stage's layer stays innermost so members share fixings in the stage problem's columns.
    fn layered(
        &self,
        lowered: &Arc<L>,
        stage: Arc<postsolve::Postsolve>,
        outer: Arc<postsolve::Postsolve>,
    ) -> Result<formation::Layered<A>, invariant::Error> {
        Ok(crushed::Crushed::new(
            crushed::Crushed::new(formation::Domain::new(self.acceptor(lowered)?), stage),
            outer,
        ))
    }

    fn acceptor(&self, lowered: &Arc<L>) -> Result<A, invariant::Error> {
        let holds = self
            .holds()
            .map_err(|_| invariant::Error::new(&"formation::pipeline::acceptor"))?;

        (self.factory)(lowered, holds)
    }

    fn holds(&self) -> Result<Rc<member::Holds>, formation::Error> {
        let (_, problem) = self.cache.relaxation()?;

        Ok(Rc::clone(self.holds.get_or_init(|| {
            Rc::new(member::Holds::new(Arc::clone(problem)))
        })))
    }
}
