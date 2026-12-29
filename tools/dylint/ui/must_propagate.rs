// compile-flags: --crate-name core_lib
#![allow(dead_code)]

mod err {
    #[derive(Debug)]
    pub struct Fatal;
}

pub use self::err::Fatal as FatalErr;

#[derive(Debug)]
struct FakeFatal;

#[derive(Debug)]
struct OtherError;

#[derive(Debug)]
enum SearchError {
    Limit(u32),
    Fatal(FatalErr),
}

#[derive(Debug)]
struct SolveError {
    context: u32,
    source: Option<Box<SearchError>>,
}

struct Wrapper<T>(T);

struct WrapperPair {
    benign: Wrapper<OtherError>,
    fatal: Wrapper<FatalErr>,
}

struct Chain {
    next: Option<Box<Chain>>,
    code: u32,
}

struct ChainWithFatal {
    next: Option<Box<ChainWithFatal>>,
    source: FatalErr,
}

type FatalResult<T> = Result<T, FatalErr>;

fn ok_other_error(res: Result<u32, OtherError>) -> u32 {
    let _ = res;
    0
}

fn ok_other_methods(res: Result<u32, OtherError>) -> Option<u32> {
    let _ = Result::<u32, OtherError>::unwrap_or(Ok(1), 0);
    let _ = res.as_ref().ok();
    let _ = res.as_ref().unwrap_or(&0);
    let _ = Result::unwrap_or_default(Ok::<u32, OtherError>(1));
    let _ = Ok::<u32, OtherError>(1).unwrap_or_else(|_| 0);
    let _ = Ok::<u32, OtherError>(1).map_or(0, |v| v);
    let _ = Ok::<u32, OtherError>(1).map_or_else(|_| 0, |v| v);
    if let Ok(val) = Ok::<u32, OtherError>(1) {
        let _ = val;
    }
    res.ok()
}

fn ok_propagate(res: Result<u32, FatalErr>) -> Result<u32, FatalErr> {
    let val = res?;
    Ok(val)
}

fn ok_explicit_match(res: Result<u32, err::Fatal>) -> u32 {
    match res {
        Ok(val) => val,
        Err(err) => panic!("{err:?}"),
    }
}

fn ok_recursive_error(res: Result<u32, Chain>) -> Option<u32> {
    res.ok()
}

fn ok_fake_fatal(res: Result<u32, FakeFatal>) -> Option<u32> {
    res.ok()
}

fn ok_generic_wrapper(res: Result<u32, Wrapper<OtherError>>) -> Option<u32> {
    res.ok()
}

fn bad_map_or(res: Result<u32, FatalErr>) -> u32 {
    res.map_or(0, |v| v)
}

fn bad_map_or_else(res: Result<u32, FatalErr>) -> u32 {
    res.map_or_else(|_| 0, |v| v)
}

fn bad_wild_assign(res: Result<(), FatalErr>) {
    _ = res;
}

fn bad_ok(res: Result<u32, FatalErr>) -> Option<u32> {
    res.ok()
}

fn bad_unwrap_or(res: Result<u32, err::Fatal>) -> u32 {
    res.unwrap_or(0)
}

fn bad_unwrap_or_default(res: FatalResult<u32>) -> u32 {
    res.unwrap_or_default()
}

fn bad_unwrap_or_else(res: Result<u32, Box<FatalErr>>) -> u32 {
    res.unwrap_or_else(|_| 7)
}

fn bad_let_underscore(res: Result<(), FatalErr>) {
    let _ = res;
}

fn bad_if_let_ok(res: Result<u32, FatalErr>) -> u32 {
    if let Ok(val) = res { val } else { 0 }
}

fn bad_let_chain_ok(flag: bool, res: Result<u32, FatalErr>) -> u32 {
    if flag && let Ok(val) = res { val } else { 0 }
}

fn bad_wrapped_enum(res: Result<u32, SearchError>) -> Option<u32> {
    res.ok()
}

fn bad_wrapped_twice(res: Result<(), SolveError>) {
    let _ = res;
}

fn bad_recursive_error(res: Result<u32, ChainWithFatal>) -> Option<u32> {
    res.ok()
}

fn bad_wrapper_visited_earlier(res: Result<u32, WrapperPair>) -> Option<u32> {
    res.ok()
}

fn bad_tuple_error(res: Result<u32, (Wrapper<OtherError>, Wrapper<FatalErr>)>) -> Option<u32> {
    res.ok()
}

fn bad_array_error(res: Result<u32, [SearchError; 2]>) -> Option<u32> {
    res.ok()
}

fn bad_slice_ref_error(res: Result<u32, &[SearchError]>) -> Option<u32> {
    res.ok()
}

fn bad_ufcs_ok(res: Result<u32, FatalErr>) -> Option<u32> {
    Result::ok(res)
}

fn bad_ufcs_unwrap_or(res: Result<u32, FatalErr>) -> u32 {
    Result::unwrap_or(res, 0)
}

trait HasErr {
    type Err;
}

struct FatalCarrier;
impl HasErr for FatalCarrier {
    type Err = FatalErr;
}

fn bad_projected_error<T: HasErr>(res: Result<u32, <FatalCarrier as HasErr>::Err>) -> Option<u32> {
    let _ = std::marker::PhantomData::<T>;
    res.ok()
}

macro_rules! swallow {
    ($res:expr) => {
        $res.ok()
    };
}

fn ok_from_macro(res: Result<u32, FatalErr>) -> Option<u32> {
    swallow!(res)
}

fn main() {}
