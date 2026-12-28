// compile-flags: --crate-name milp_core
#![allow(dead_code)]

struct Scattered;
struct BitSet;
struct Worklist;
struct SolveScratch;
struct DfsScratch;
struct EtaElimScratch;

struct Model;
struct SimplexCore;
struct WorkingView;
struct ScaledLp;
struct Scaling;
struct StandardForm;
struct Factorization;
struct State;
struct NormalFactor;
struct Basis;
struct Iterate;
struct Partition;

struct DualCtx {
    flip_rhs: Scattered,
    flip_sol: Scattered,
}

struct OneScratchCtx {
    s: Scattered,
}

struct InnerOwner<'a> {
    form: &'a StandardForm,
}

pub struct PubCtx {
    a: Scattered,
    b: BitSet,
}

struct OuterCtx {
    inner: DualCtx,
}

struct BadModelBorrow<'a> {
    model: &'a Model,
    a: Scattered,
    b: BitSet,
}

struct BadCoreMutBorrow<'a> {
    core: &'a mut SimplexCore,
    a: Worklist,
    b: SolveScratch,
}

struct BadWorkingViewBorrow<'a> {
    view: &'a WorkingView,
    a: Scattered,
    b: BitSet,
}

struct BadScaledLpBorrow<'a> {
    lp: &'a ScaledLp,
    a: Scattered,
    b: BitSet,
}

struct BadScalingBorrow<'a> {
    scaling: &'a Scaling,
    a: Scattered,
    b: BitSet,
}

struct BadStandardFormBorrow<'a> {
    form: &'a StandardForm,
    a: Scattered,
    b: BitSet,
}

struct BadOwnedState {
    fact: Factorization,
    a: DfsScratch,
    b: EtaElimScratch,
}

struct BadWithState {
    state: State,
    a: Scattered,
    b: Worklist,
}

struct BadWithNormalFactor {
    normal: NormalFactor,
    a: BitSet,
    b: SolveScratch,
}

struct BadWithBasis {
    basis: Basis,
    a: Scattered,
    b: BitSet,
}

struct BadWithIterate {
    iterate: Iterate,
    a: Scattered,
    b: BitSet,
}

struct BadWithPartition {
    partition: Partition,
    a: Scattered,
    b: BitSet,
}

struct BadCtxWrapper<'a> {
    scaling: &'a Scaling,
    ctx: DualCtx,
}

struct BadOptionBoxCtx {
    basis: Basis,
    ctx: Option<Box<DualCtx>>,
}

struct BadCombinedCtx<'a> {
    view: &'a WorkingView,
    ctx: OneScratchCtx,
    extra: BitSet,
}

struct BadInnerOwner<'a> {
    owner: InnerOwner<'a>,
    a: Scattered,
    b: BitSet,
}

struct OkSingleScratch<'a> {
    model: &'a Model,
    a: Scattered,
}

struct OkScratchOnly {
    a: Scattered,
    b: BitSet,
}

struct OkOwnedModel {
    model: Model,
    a: Scattered,
    b: BitSet,
}

struct OkOwnedWorkingView {
    view: WorkingView,
    a: Scattered,
    b: BitSet,
}

struct OkBorrowedScratch<'a> {
    model: &'a Model,
    scratch: &'a mut DualCtx,
}

struct OkPublicCtx<'a> {
    model: &'a Model,
    ctx: PubCtx,
}

struct OkTwoLevel<'a> {
    model: &'a Model,
    outer: OuterCtx,
}

struct OkSelfRecursive {
    next: Option<Box<OkSelfRecursive>>,
    a: Scattered,
    b: BitSet,
}

fn main() {}
