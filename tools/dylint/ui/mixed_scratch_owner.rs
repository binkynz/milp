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
struct Factorization;
struct State;
struct NormalFactor;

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

fn main() {}
