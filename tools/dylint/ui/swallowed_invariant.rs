// compile-flags: --crate-name milp_core
#![allow(dead_code, foreign_free_fn)]

mod invariant {
    #[derive(Debug)]
    pub struct Error;
}

pub use self::invariant::Error as InvariantError;

#[derive(Debug)]
struct FakeInvariantError;

#[derive(Debug)]
struct OtherError;

#[derive(Debug)]
enum SearchError {
    Limit(u32),
    Invariant(InvariantError),
}

#[derive(Debug)]
struct SolveError {
    context: u32,
    source: Option<Box<SearchError>>,
}

struct Wrapper<T>(T);

struct WrapperPair {
    benign: Wrapper<OtherError>,
    invariant: Wrapper<InvariantError>,
}

struct Chain {
    next: Option<Box<Chain>>,
    code: u32,
}

struct ChainWithInvariant {
    next: Option<Box<ChainWithInvariant>>,
    source: InvariantError,
}

type InvResult<T> = Result<T, InvariantError>;

fn ok_other_error(res: Result<u32, OtherError>) -> u32 {
    let _ = res;
    0
}

fn ok_other_methods(res: Result<u32, OtherError>) -> Option<u32> {
    let _ = Result::<u32, OtherError>::unwrap_or(Ok(1), 0);
    res.ok()
}

fn ok_propagate(res: Result<u32, InvariantError>) -> Result<u32, InvariantError> {
    let val = res?;
    Ok(val)
}

fn ok_explicit_match(res: Result<u32, invariant::Error>) -> u32 {
    match res {
        Ok(val) => val,
        Err(err) => panic!("{err:?}"),
    }
}

fn ok_recursive_error(res: Result<u32, Chain>) -> Option<u32> {
    res.ok()
}

fn ok_fake_invariant_error(res: Result<u32, FakeInvariantError>) -> Option<u32> {
    res.ok()
}

fn bad_map_or(res: Result<u32, InvariantError>) -> u32 {
    res.map_or(0, |v| v)
}

fn bad_map_or_else(res: Result<u32, InvariantError>) -> u32 {
    res.map_or_else(|_| 0, |v| v)
}

fn bad_wild_assign(res: Result<(), InvariantError>) {
    _ = res;
}

fn ok_generic_wrapper(res: Result<u32, Wrapper<OtherError>>) -> Option<u32> {
    res.ok()
}

fn bad_ok(res: Result<u32, InvariantError>) -> Option<u32> {
    res.ok()
}

fn bad_unwrap_or(res: Result<u32, invariant::Error>) -> u32 {
    res.unwrap_or(0)
}

fn bad_unwrap_or_default(res: InvResult<u32>) -> u32 {
    res.unwrap_or_default()
}

fn bad_unwrap_or_else(res: Result<u32, Box<InvariantError>>) -> u32 {
    res.unwrap_or_else(|_| 7)
}

fn bad_let_underscore(res: Result<(), InvariantError>) {
    let _ = res;
}

fn bad_let_underscore_mod_err(res: Result<(), invariant::Error>) {
    let _ = res;
}

fn bad_wrapped_enum(res: Result<u32, SearchError>) -> Option<u32> {
    res.ok()
}

fn bad_wrapped_twice(res: Result<(), SolveError>) {
    let _ = res;
}

fn bad_recursive_error(res: Result<u32, ChainWithInvariant>) -> Option<u32> {
    res.ok()
}

fn bad_wrapper_visited_earlier(res: Result<u32, WrapperPair>) -> Option<u32> {
    res.ok()
}

fn bad_tuple_error(res: Result<u32, (Wrapper<OtherError>, Wrapper<InvariantError>)>) -> Option<u32> {
    res.ok()
}

fn bad_array_error(res: Result<u32, [SearchError; 2]>) -> Option<u32> {
    res.ok()
}

fn bad_slice_ref_error(res: Result<u32, &[SearchError]>) -> Option<u32> {
    res.ok()
}

macro_rules! swallow {
    ($res:expr) => {
        $res.ok()
    };
}

fn ok_from_macro(res: Result<u32, InvariantError>) -> Option<u32> {
    swallow!(res)
}

fn main() {}
